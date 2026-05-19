import numpy as np
import matplotlib.pyplot as plt


NODE_INDC = [0, 0, 1, 1, 2, 2, 3, 3]
FORWARD_INDC = [0, 1, 2, 3, 0, 1, 2, 3]
FORWARD_IN = [-1, 1, 1, -1, 1, -1, -1, 1]
FORWARD_OUT = [-1, 1, -1, 1, 1, -1, 1, -1]
BACKWARD_INDC = [0, 2, 0, 2, 1, 3, 1, 3]
BACKWARD_IN = [-1, 1, 1, -1, 1, -1, -1, 1]
BACKWARD_OUT = [-1, 1, 1, -1, -1, 1, 1, -1]


node_indc = np.array(NODE_INDC)
forward_indc = np.array(FORWARD_INDC)
forward_in = np.array(FORWARD_IN)
forward_out = np.array(FORWARD_OUT)
perm = np.tile(np.arange(0, 8), 4)[np.repeat(node_indc, 4) == np.tile(forward_indc, 4)]
backward_indc = node_indc[perm]
backward_in = forward_in[perm]
backward_out = forward_out[perm]

NCOLS = 10000

class Trellis:
    def __init__(self, n_cols: int = NCOLS, fully_connected_end: bool = False):
        forward_transitions = np.ones((8, n_cols-1))
        edge = np.array([0])
        for i in range(2):
            forward_transitions[:,i] = 0
            forward_transitions[np.isin(node_indc, edge), i] = 1
            edge = forward_indc[np.isin(node_indc, edge)]
        if not fully_connected_end:
            edge = np.array([0])
            for i in range(n_cols-2, n_cols-2-2, -1):
                forward_transitions[:,i] = 0
                forward_transitions[np.isin(forward_indc, edge), i] = 1
                edge = node_indc[np.isin(forward_indc, edge)]

        backward_transitions = np.copy(forward_transitions)
        for col in range(n_cols-1):
            backward_transitions[:, col] = forward_transitions[perm, col]

        self.n_cols = n_cols
        self.fully_connected_end = fully_connected_end
        self.forward_transitions = forward_transitions
        self.backward_transitions = backward_transitions


def encode(u: np.ndarray, trellis: Trellis):
    forward_transitions = trellis.forward_transitions
    # Compute parity outputs
    parity = np.zeros_like(u)
    current_indx = 0
    for i in range(len(u)):
        val = u[i]
        next = (node_indc == current_indx) & (forward_in == val)
        parity[i] = forward_out[next][0]
        current_indx = forward_indc[next][0]
    if len(u) <= trellis.n_cols - 3:
        # Compute extra parity outputs
        stream_extra = np.zeros(2)
        parity_extra = np.zeros(2)
        for col in range(-2, 0):
            next = (forward_transitions[:, col] == 1) & (node_indc == current_indx)
            stream_extra[col] = forward_in[next][0]
            parity_extra[col]= forward_out[next][0]
            current_indx = forward_indc[next][0]
        # Concatenate extra outputs with original
        u = np.concatenate((u, stream_extra))
        parity = np.concatenate((parity, parity_extra))
    # Concatenate input stream with parity stream
    encoded = np.column_stack((u, parity))
    return (encoded, u)


def compute_gama(y: np.ndarray, var: float, La: np.ndarray, trellis: Trellis):
    forward_transitions = trellis.forward_transitions
    Lc = 2 / var
    correct = np.array([forward_in, forward_out]).T
    uk = correct[:,0]
    xk = correct[:,1]
    gama = np.zeros_like(forward_transitions)
    for k in range(np.size(forward_transitions, 1)):
        yk = np.tile(y[k, :], np.size(forward_transitions, 0)).reshape((np.size(forward_transitions, 0), 2))
        yks = yk[:,0]
        ykp = yk[:,1]
        gamma_col = 0.5 *Lc * xk * ykp + 0.5 * uk * (Lc * yks + La[k])
        gama[:, k] = gamma_col
    gama = gama * forward_transitions + np.log(forward_transitions)
    return gama


def compute_alpha(gama: np.ndarray):
    alpha = np.zeros((4, np.size(gama, 1)))
    alpha[:, 0] = 0
    for k in range(1, np.size(gama, 1)):
        mult = alpha[backward_indc, k-1] + gama[perm, k-1]
        alpha[:, k] = np.max(mult.reshape((4, -1)), axis=1)
    return alpha

def compute_beta(gama: np.ndarray):
    beta = np.zeros((4, np.size(gama, 1)))
    beta[:, -1] = 0
    for k in range(np.size(gama, 1)-2, -1, -1):
        mult = beta[forward_indc, k+1] + gama[:, k+1]
        beta[:, k] = np.max(mult.reshape((4, -1)), axis=1)
    return beta

def compute_l(alpha: np.ndarray, beta: np.ndarray, gama: np.ndarray):
    L = np.zeros(np.size(alpha, 1))
    for k in range(np.size(alpha, 1)):
        upper = forward_in == 1
        lower = forward_in == -1
        L[k] = np.max(alpha[node_indc[upper], k] + beta[forward_indc[upper], k] + gama[upper, k]) \
               - np.max(alpha[node_indc[lower], k] + beta[forward_indc[lower], k] + gama[lower, k])
    return L

def decode(y: np.ndarray, var: float, trellis: Trellis, La: np.ndarray = None):
    La = np.zeros(trellis.n_cols-1) if La is None else La
    gama = compute_gama(y, var, La, trellis)
    alpha = compute_alpha(gama)
    beta = compute_beta(gama)
    L = compute_l(alpha, beta, gama)
    decoded = np.zeros_like(L)
    decoded[L > 0] = 1
    decoded[L < 0] = -1
    return (decoded, L)


def encode_turbo(u: np.ndarray, perm12: np.ndarray, trellis1: Trellis, trellis2: Trellis):
    encoded1, u1 = encode(u, trellis1)
    u2 = u1[perm12]
    encoded2, u2 = encode(u2, trellis2)
    encoded = np.column_stack((encoded1, encoded2[:,1]))
    return (encoded, u1)


def decode_turbo(y: np.ndarray, var: float, trellis1: Trellis, trellis2: Trellis, perm12: np.ndarray, n_iters: int = 5):
    Lc = 2 / var
    perm21 = np.argsort(perm12)
    La = np.zeros(len(perm12))
    y1 = y[:, [0, 1]]
    y2 = y[:, [0, 2]]
    y2[:, 0] = y2[perm12, 0]
    for i in range(n_iters):
        decoded1, L1 = decode(y1, var, trellis1, La)
        La1_extrinsic = L1 - Lc * y1[:, 0] - La
        La = La1_extrinsic[perm12]

        decoded2, L2 = decode(y2, var, trellis2, La)
        La2_extrinsic = L2 - Lc * y2[:, 0] - La
        La = La2_extrinsic[perm21]
        
    decoded = decoded2[perm21]
    return (decoded, La)


def plot_shannon_limit():
    rate = 1 / 3  # systematic bit + 2 parity bits
    shannon_db = 10 * np.log10(2**(2 * rate) - 1)  # SNR at Shannon limit for the given rate

    # Draw vertical line at Shannon limit
    plt.axvline(
        x=shannon_db,
        color='black',
        linestyle='--',
        linewidth=1.5,
        label=f"Shannon Limit (Rate={rate:.2f}) = {shannon_db:.2f} dB"
    )



# trellis1 = Trellis()
# trellis2 = Trellis(fully_connected_end=True)
# perm12 = np.arange(NCOLS-1)
# np.random.shuffle(perm12)
# perm21 = np.argsort(perm12)
# var = 1
# u = np.array([-1, -1, 1])
# x, u = encode_turbo(u, perm12, trellis1, trellis2)
# print(u)
# noise = np.random.normal(size=x.shape, scale=np.sqrt(var))
# y = x + noise
# decoded, L = decode_turbo(y, var, trellis1, trellis2, perm12)
# print(L)
# print(decoded)

for n_cols in [100, 1000, 4000, 10000]:
    print(f"Simulating for Trellis Size={n_cols}...")
    trellis1 = Trellis(n_cols=n_cols)
    trellis2 = Trellis(n_cols=n_cols, fully_connected_end=True)
    perm12 = np.arange(n_cols-1)
    np.random.shuffle(perm12)
    perm21 = np.argsort(perm12)
    snr_arr_db = np.linspace(0, 3, 15)
    snr_arr = 10 ** (snr_arr_db / 10)
    ber = np.zeros(len(snr_arr))
    for k in range(len(snr_arr)):
        snr = snr_arr[k]
        print(f"  SNR={snr_arr_db[k]:.2f}  ...")
        var = 1 / (2 * snr)
        N = 10
        for n in range(N):
            print(f"\r    Run {n+1}/{N}  ...", end="")
            u = np.random.randint(0, 2, n_cols-3) * 2 - 1
            x, u = encode_turbo(u, perm12, trellis1, trellis2)
            noise = np.random.normal(size=x.shape, scale=np.sqrt(var))
            y = x + noise
            decoded, L = decode_turbo(y, var, trellis1, trellis2, perm12)
            ber[k] += np.mean(decoded != u)
        print()
        ber[k] /= N
        if ber[k] < 1e-5:
            break

    plt.semilogy(snr_arr_db, ber, label=f"Trellis Size={n_cols}")

plot_shannon_limit()

plt.xlabel('SNR (db)')
plt.ylabel('BER')
plt.legend()
plt.show()


trellis1 = Trellis()
trellis2 = Trellis(fully_connected_end=True)
perm12 = np.arange(NCOLS-1)
np.random.shuffle(perm12)
perm21 = np.argsort(perm12)
snr_arr_db = np.linspace(0, 3, 15)
snr_arr = 10 ** (snr_arr_db / 10)
for n_iterations in [1, 3, 6, 18]:
    print(f"Simulating for N Iterations={n_iterations}...")
    ber = np.zeros(len(snr_arr))
    for k in range(len(snr_arr)):
        snr = snr_arr[k]
        print(f"  SNR={snr_arr_db[k]:.2f}  ...")
        var = 1 / (2 * snr)
        N = 20
        for n in range(N):
            print(f"\r    Run {n+1}/{N}  ...", end="")
            u = np.random.randint(0, 2, NCOLS-3) * 2 - 1
            x, u = encode_turbo(u, perm12, trellis1, trellis2)
            noise = np.random.normal(size=x.shape, scale=np.sqrt(var))
            y = x + noise
            decoded, L = decode_turbo(y, var, trellis1, trellis2, perm12, n_iters=n_iterations)
            ber[k] += np.mean(decoded != u)
        print()
        ber[k] /= N
        if ber[k] < 1e-5:
            break
    plt.semilogy(snr_arr_db, ber, label=f"N Iterations={n_iterations}")

plot_shannon_limit()

plt.xlabel('SNR (db)')
plt.ylabel('BER')
plt.legend()
plt.show()