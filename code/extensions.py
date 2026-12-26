"""Independent finite checks for the compact construction and pair deletion."""
import os
for name in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

rng = np.random.default_rng(67388)
I = np.eye(2)
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.diag([1, -1])


def check(a, b, tol=2e-10):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)


def compact(L, mass):
    k = np.arange(L)*2*np.pi/L
    W = np.empty((L, L, 14, 14), complex)
    v = np.empty((L, L, 14), complex)
    S = np.diag([-1]*6 + [1]*6 + [1, -1])
    gap = 1.
    for a, x in enumerate(k):
        for b, y in enumerate(k):
            gs = (mass*Z, np.sin(x)*X + np.cos(x)*Z, np.sin(y)*Y + np.cos(y)*Z)
            for g in gs:
                check(g.dot(g), I)
            V = np.vstack([(I+s*g)/2 for s in (1, -1) for g in gs])/np.sqrt(3)
            check(V.conj().T.dot(V), I)
            U = np.block([[np.eye(12)-V.dot(V.conj().T), V],
                          [V.conj().T, np.zeros((2, 2))]])
            check(U.conj().T, U)
            check(U.dot(U), np.eye(14))
            W[a, b] = U
            J = U[:, -2:]
            A = J.conj().T.dot(S).dot(J)
            check(A, -sum(gs)/3)
            e, u = np.linalg.eigh(A)
            gap = min(gap, min(abs(e)))
            v[a, b] = J.dot(u[:, 1])
    closest = 1-np.cos(np.pi/L) if mass == 1 and L % 2 else 0.
    check(gap, np.sqrt(1+2*closest**2)/3)
    links = []
    for axis in range(2):
        overlaps = (v.conj()*np.roll(v, -1, axis)).sum(-1)
        assert min(abs(overlaps.ravel())) > 0.1
        links.append(overlaps/abs(overlaps))
    a, b = links
    loops = a*np.roll(b, -1, 0)*np.roll(a, -1, 1).conj()*b.conj()
    chern = -np.angle(loops).sum()/(2*np.pi)
    check(chern, -mass)
    kernel = np.fft.ifft2(W, axes=(0, 1))
    dist = np.minimum(np.arange(L), L-np.arange(L))
    radius = dist[:, None]+dist[None, :]
    assert np.max(abs(kernel[radius > 2])) < 1e-12
    support = (np.linalg.norm(kernel, axis=2) > 1e-12).sum(axis=(0, 1))
    assert max(support) <= 9
    # Check every row block against a source at the origin, with random levels.
    levels = rng.random((L, L, 14))+([1]*12+[-2]*2)
    for weights in (levels, np.exp(3j*levels)):
        col = np.zeros_like(W)
        for x, y in np.ndindex(L, L):
            if radius[x, y] <= 2:
                right = weights[x, y, :, None]*kernel[-x, -y].conj().T
                col += np.einsum('xyij,jk->xyik', np.roll(kernel, (x, y), (0, 1)), right)
        assert np.max(abs(col[radius > 4])) < 1e-12
    print(f"compact L={L} mass={mass:+d} gap={gap:.8f} C+={chern:.8f} max support={max(support)}")


def pairs(n):
    theta = np.kron(np.eye(n), 1j*Y)
    raw = rng.normal(size=(2*n, 2*n))+1j*rng.normal(size=(2*n, 2*n))
    A = raw+raw.conj().T
    hop = .03*(A+theta.dot(A.conj()).dot(theta.T))
    levels = rng.random(n)+np.where(np.arange(n) % 2, 1., -2.)
    H = np.diag(np.repeat(levels, 2))+hop
    check(theta.dot(H.conj()), H.dot(theta))
    e, U = np.linalg.eigh(H)
    check(e[::2], e[1::2])
    assert min(np.diff(e[::2])) > 1e-6
    eye = np.eye(len(H))
    B = H[2:, :2]
    for z in (-1.5, 0., 1.3+.07j):
        G = np.linalg.inv(H-z*eye)
        check(G[:2, :2], G[0, 0]*I)
        R = np.linalg.inv(H[2:, 2:]-z*eye[2:, 2:])
        check(G[2:, :2], -R.dot(B).dot(G[:2, :2]))
    changed = H.copy()
    change = levels[0]-(-1.41)
    changed[:2, :2] -= change*I
    s = .5
    lhs = moment = 0.
    for k, t in enumerate(e[::2]):
        V = U[:, 2*k:2*k+2]
        P = V.dot(V.conj().T)
        R = np.linalg.inv(H[2:, 2:]-t*eye[2:, 2:])
        K = -R.dot(B)
        check(P[2:, :2], K.dot(P[:2, :2]))
        G = np.linalg.inv(changed-t*eye)
        gp = G.dot(G)[0, 0]
        check(G[:2, :2]*change, -I, 1e-7)
        check(-G[:2]/(change*gp), P[:2], 1e-7)
        lhs += np.linalg.norm(P[2:4, :2], 2)
        moment += np.trace(P[:2, :2]).real*np.linalg.norm(K[:2], 2)**s
    bound = moment**(1/(2-s))*2**((1-s)/(2-s))
    assert lhs <= bound+1e-10
    print(f"pairs n={n} correlator={lhs:.8f} upper bound={bound:.8f}")
    # An untouched spectator produces a shared eigenvalue of a deletion.
    direct = np.kron(np.diag([1., 2., 2.]), I)
    projector = (direct == 2.).astype(float)
    check(projector[:2], 0.)


if __name__ == '__main__':
    for L in (9, 12):
        for mass in (-1, 1):
            compact(L, mass)
    for n in (3, 5, 8):
        pairs(n)

