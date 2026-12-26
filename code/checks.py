"""Small cross-checks for the finite models. These are not used in the proofs."""
import numpy as np
from figures import bands, frame, grid, fourier_matrix, spin, X, diag_levels


def compare(a, b):
    np.testing.assert_allclose(a, b, atol=2e-11, rtol=0)


def direct_grid(L):
    """Independently sum Fourier modes for one source, including wraparound."""
    x, y = grid(L)
    U = frame(L)
    _, p = bands(x, y)
    q = np.eye(2) - p
    lower, upper = U[..., :2], U[..., 2:]
    adj = lambda a: a.swapaxes(-2, -1).conj()
    compare(adj(lower) @ spin @ lower, 2*p - np.eye(2))
    compare(adj(upper) @ spin @ upper, np.eye(2) - 2*p)
    _, partner = bands(-x, -y)
    compare(partner.conj(), X @ q @ X)
    W = fourier_matrix(U)
    for a in range(L):
        for b in range(L):
            phase = np.exp(1j*(x*a+y*b))
            block = (phase[..., None, None]*U).mean(axis=(0, 1))
            start = 4*(a*L+b)
            compare(W[start:start+4, :4], block)
    compare(W.conj().T.dot(W), np.eye(4*L*L))
    return W


def cuts(L):
    W = direct_grid(L)
    rng = np.random.default_rng(1000+L)
    levels = diag_levels(rng, L)
    H = (W*levels).dot(W.conj().T)
    eig, basis = np.linalg.eigh(H)
    compare(eig, np.sort(levels))
    spin_diagonal = np.tile(np.diag(spin), L*L)
    S = W.conj().T.dot(spin_diagonal[:, None]*W)
    for E in [-2.1, -2, -1.5, -1, 0, 1, 1.5, 2, 2.1, levels[0]]:
        mask = levels <= E
        V = W[:, mask]
        # Use exact labelled occupancy for the cut at a sampled eigenvalue.
        if E != levels[0]:
            Y = basis[:, eig <= E]
            compare(V.dot(V.conj().T), Y.dot(Y.conj().T))
        A = S[np.ix_(mask, mask)]
        B = S[np.ix_(mask, ~mask)]
        D = S[np.ix_(~mask, ~mask)]
        compare(A.dot(B), -B.dot(D))
        compare(B.conj().T.dot(B) + D.dot(D), np.eye(len(D)))
        a, d = np.linalg.eigvalsh(A), np.linalg.eigvalsh(D)
        compare(a[abs(a) < 1-1e-8], -d[abs(d) < 1-1e-8][::-1])
        if -1 <= E <= 1:
            compare(abs(a), np.ones_like(a))
    # A one-site deletion in a disconnected finite subset.
    idx = np.sort(rng.choice(len(levels), len(levels)//2, replace=False))
    h = H[np.ix_(idx, idx)]
    for z in [-1.5, 0, 1.35+0.07j]:
        matrix = h - z*np.eye(len(h))
        G = np.linalg.inv(matrix)
        deleted = np.linalg.inv(matrix[1:, 1:])
        compare(G[0, 1:], -G[0, 0]*h[0, 1:].dot(deleted))


if __name__ == "__main__":
    for side in (2, 3, 4, 5):
        cuts(side)
    print("Fourier, spin, threshold, hole and deleted-resolvent checks passed.")

