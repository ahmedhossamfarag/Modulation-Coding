import numpy as np
import matplotlib.pyplot as plt


NODE_INDC = [0, 0, 1, 1, 2, 2, 3, 3]
FORWARD_INDC = [0, 1, 2, 3, 0, 1, 2, 3]
FORWARD_IN = [-1, 1, 1, -1, 1, -1, -1, 1]
FORWARD_OUT = [-1, 1, -1, 1, 1, -1, 1, -1]
BACKWARD_INDC = [0, 2, 0, 2, 1, 3, 1, 3]
BACKWARD_IN = [-1, 1, 1, -1, 1, -1, -1, 1]
BACKWARD_OUT = [-1, 1, 1, -1, -1, 1, 1, -1]

NCOLS = 2000

node_indc = np.array(NODE_INDC)
forward_indc = np.array(FORWARD_INDC)
forward_in = np.array(FORWARD_IN)
forward_out = np.array(FORWARD_OUT)
perm = np.tile(np.arange(0, 8), 4)[np.repeat(node_indc, 4) == np.tile(forward_indc, 4)]
backward_indc = node_indc[perm]
backward_in = forward_in[perm]
backward_out = forward_out[perm]

forward_transitions = np.ones((8, NCOLS-1))
edge = np.array([0])
for i in range(2):
    forward_transitions[:,i] = 0
    forward_transitions[np.isin(node_indc, edge), i] = 1
    edge = forward_indc[np.isin(node_indc, edge)]
edge = np.array([0])
for i in range(NCOLS-2, NCOLS-2-2, -1):
    forward_transitions[:,i] = 0
    forward_transitions[np.isin(forward_indc, edge), i] = 1
    edge = node_indc[np.isin(forward_indc, edge)]

backward_transitions = np.copy(forward_transitions)
for col in range(NCOLS-1):
    backward_transitions[:, col] = forward_transitions[perm, col]

def encode(u: np.ndarray):
    # Compute parity outputs
    parity = np.zeros_like(u)
    current_indx = 0
    for i in range(len(u)):
        val = u[i]
        next = (node_indc == current_indx) & (forward_in == val)
        parity[i] = forward_out[next][0]
        current_indx = forward_indc[next][0]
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


def compute_gama(y: np.ndarray, var: float):
    correct = np.array([forward_in, forward_out]).T
    gama = np.zeros_like(forward_transitions)
    for k in range(np.size(forward_transitions, 1)):
        yk = np.tile(y[k, :], np.size(forward_transitions, 0)).reshape((np.size(forward_transitions, 0), 2))
        gamma_col = np.prod(np.exp(-np.square(correct - yk)/(2*var)), axis=1) / (4*np.pi*var) 
        gama[:, k] = gamma_col
    gama = gama * forward_transitions
    return gama


def compute_alpha(gama: np.ndarray):
    alpha = np.zeros((4, np.size(gama, 1)))
    alpha[:, 0] = 1
    for k in range(1, np.size(gama, 1)):
        mult = alpha[backward_indc, k-1] * gama[perm, k-1]
        col = np.sum(mult.reshape((4, -1)), axis=1)
        s = col.sum()
        alpha[:, k] = col / s if s > 0 else col  # normalize
    return alpha

def compute_beta(gama: np.ndarray):
    beta = np.zeros((4, np.size(gama, 1)))
    beta[:, -1] = 1
    for k in range(np.size(gama, 1)-2, -1, -1):
        mult = beta[forward_indc, k+1] * gama[:, k+1]
        col = np.sum(mult.reshape((4, -1)), axis=1)
        s = col.sum()
        beta[:, k] = col / s if s > 0 else col  # normalize
    return beta

def compute_l(alpha: np.ndarray, beta: np.ndarray, gama: np.ndarray):
    L = np.zeros(np.size(alpha, 1))
    for k in range(np.size(alpha, 1)):
        upper = forward_in == 1
        lower = forward_in == -1
        L[k] = np.log(np.sum(alpha[node_indc[upper], k] * beta[forward_indc[upper], k] * gama[upper, k]) \
               / np.sum(alpha[node_indc[lower], k] * beta[forward_indc[lower], k] * gama[lower, k]))
    return L

def decode(y: np.ndarray, var: float):
    gama = compute_gama(y, var)
    alpha = compute_alpha(gama)
    beta = compute_beta(gama)
    L = compute_l(alpha, beta, gama)
    decoded = np.zeros_like(L)
    decoded[L > 0] = 1
    decoded[L < 0] = -1
    return (decoded, L)



# var = 0.1
# u = np.array([1, -1, 1])
# x, u = encode(u)
# print(u)
# noise = np.random.normal(size=x.shape, scale=np.sqrt(var))
# y = x + noise
# decoded, L = decode(y, var)
# print(L)
# print(decoded)

snr_arr = np.linspace(0.2, 4, 20)
ber = np.zeros(len(snr_arr))
for k in range(len(snr_arr)):
    snr = snr_arr[k]
    var = 1 / (2 * snr)
    N = 10
    for n in range(N):
        u = np.random.randint(0, 2, NCOLS-3) * 2 - 1
        x, u = encode(u)
        noise = np.random.normal(size=x.shape, scale=np.sqrt(var))
        y = x + noise
        decoded, L = decode(y, var)
        ber[k] += np.mean(decoded != u)
    ber[k] /= N

plt.semilogy(10 * np.log10(snr_arr), ber)
plt.xlabel('SNR (db)')
plt.ylabel('BER')
plt.show()
