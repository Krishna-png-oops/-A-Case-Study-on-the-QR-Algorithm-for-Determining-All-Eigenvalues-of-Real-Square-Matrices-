"""Francis implicit double-shift QR algorithm (real arithmetic)."""
import numpy as np

EPS = np.finfo(float).eps

def _reflector(x):
    """v such that (I - 2vv^T)x is a multiple of e1; None if nothing to do."""
    v = np.array(x, dtype=float)
    scale = np.abs(v).max()
    if scale == 0:
        return None
    v /= scale
    v[0] += np.copysign(np.linalg.norm(v), v[0])
    return v / np.linalg.norm(v)

def _apply(H, Q, v, i):
    """Similarity transform by the reflector v acting from index i."""
    j = i + len(v)
    H[i:j, :] -= 2 * np.outer(v, v @ H[i:j, :])
    H[:, i:j] -= 2 * np.outer(H[:, i:j] @ v, v)
    Q[:, i:j] -= 2 * np.outer(Q[:, i:j] @ v, v)

def hessenberg(A):
    H = np.array(A, dtype=float)
    n = len(H)
    Q = np.eye(n)
    for k in range(n - 2):
        v = _reflector(H[k+1:, k])
        if v is not None:
            _apply(H, Q, v, k + 1)
            H[k+2:, k] = 0
    return H, Q

def _split_2x2(H, Q, i):
    """Return the eigenvalues of the block at i; triangularise it if they are real."""
    a, b, c, d = H[i:i+2, i:i+2].ravel()
    p = (a - d) / 2
    disc = p*p + b*c
    if disc < 0:
        re, im = (a + d) / 2, np.sqrt(-disc)
        return [complex(re, im), complex(re, -im)]
    z = p + np.copysign(np.sqrt(disc), p)
    if c != 0:
        r = np.hypot(z, c)
        G = np.array([[z, -c], [c, z]]) / r
        H[i:i+2, :] = G.T @ H[i:i+2, :]
        H[:, i:i+2] = H[:, i:i+2] @ G
        Q[:, i:i+2] = Q[:, i:i+2] @ G
        H[i+1, i] = 0
    return [complex(H[i, i]), complex(H[i+1, i+1])]

def _bulge(H, Q, lo, hi, s, t):
    """Chase one double-shift bulge (shift sum s, product t) through H[lo:hi]."""
    h = H[lo:lo+3, lo:lo+3]
    col = [h[0,0]*h[0,0] + h[0,1]*h[1,0] - s*h[0,0] + t,
           h[1,0]*(h[0,0] + h[1,1] - s),
           h[1,0]*h[2,1]]
    for k in range(lo, hi - 1):
        if k > lo:
            col = H[k:min(k+3, hi), k-1].copy()
        v = _reflector(col)
        if v is not None:
            _apply(H, Q, v, k)
        if k > lo:
            H[k+1:min(k+3, hi), k-1] = 0

def _shift_pairs(block):
    """(sum, product) pairs built from the eigenvalues of a trailing block."""
    ev = eig_qr(block)[0]
    reals = sorted(e.real for e in ev if e.imag == 0)
    pairs = [(2*e.real, abs(e)**2) for e in ev if e.imag > 0]
    pairs += [(a + b, a*b) for a, b in zip(reals[::2], reals[1::2])]
    return pairs

def _early_deflate(H, Q, lo, hi, w):
    """Simplified aggressive early deflation on the trailing w x w window."""
    k = hi - w
    _, T, V, _ = eig_qr(H[k:hi, k:hi])
    spike = H[k, k-1] * V[0, :]
    end = w
    while end > 0:                       # test blocks from the bottom up
        size = 2 if end > 1 and T[end-1, end-2] != 0 else 1
        ref = np.abs(T[end-size:end, end-size:end]).max()
        if np.abs(spike[end-size:end]).max() > EPS * ref:
            break
        end -= size
    if end == w:
        return 0
    H[k:hi, :] = V.T @ H[k:hi, :]
    H[:, k:hi] = H[:, k:hi] @ V
    Q[:, k:hi] = Q[:, k:hi] @ V
    H[k:hi, k:hi] = T
    spike[end:] = 0
    H[k:hi, k-1] = spike
    top = k + end
    for j in range(k - 1, top - 2):      # restore Hessenberg form
        v = _reflector(H[j+1:top, j])
        if v is not None:
            _apply(H, Q, v, j + 1)
        H[j+2:top, j] = 0
    return w - end

def eig_qr(A, max_iter_per_eig=60, shifts=2, aed=False):
    """Return eigenvalues, real Schur form T, orthogonal Q (A = Q T Q^T), history."""
    if np.iscomplexobj(A):
        raise ValueError("Matrix must be real")
    A = np.array(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or A.size == 0:
        raise ValueError("Matrix must be square")
    if not np.isfinite(A).all():
        raise ValueError("Matrix has NaN or infinity")
    scale = np.abs(A).max() or 1.0
    H, Q = hessenberg(A / scale)
    norm = np.linalg.norm(H)
    n = len(H)
    hi, its, values, history = n, 0, [], []
    while hi > 0:
        lo = hi - 1
        while lo > 0:                      # find a negligible subdiagonal entry
            size = abs(H[lo-1, lo-1]) + abs(H[lo, lo]) or norm
            if abs(H[lo, lo-1]) <= EPS * size:
                H[lo, lo-1] = 0
                break
            lo -= 1
        if hi - lo <= 2:                   # deflate a 1x1 or 2x2 block
            if hi - lo == 1:
                values.append(complex(H[lo, lo]))
            else:
                values += _split_2x2(H, Q, lo)
            hi, its = lo, 0
            continue
        if aed and hi - lo > 24 and _early_deflate(H, Q, lo, hi, 12):
            its = 0
            continue
        its += 1
        if its > max_iter_per_eig:
            raise RuntimeError("QR iteration did not converge")
        history.append((hi, abs(H[hi-1, hi-2])))
        if its % 10 == 0:                  # exceptional shift
            w = abs(H[hi-1, hi-2]) + abs(H[hi-2, hi-3])
            s, t = 2*H[hi-1, hi-1] + 1.5*w, (H[hi-1, hi-1] + .75*w)**2 + .4375*w*w
        else:                              # double shift: trace and determinant
            a, b, c, d = H[hi-2:hi, hi-2:hi].ravel()
            s, t = a + d, a*d - b*c
        pairs = [(s, t)]
        if shifts > 2 and its % 10 and hi - lo > 2*shifts:   # multishift sweep
            pairs = _shift_pairs(H[hi-shifts:hi, hi-shifts:hi]) or pairs
        for s, t in pairs:
            _bulge(H, Q, lo, hi, s, t)
    return np.array(values[::-1]) * scale, H * scale, Q, history

def verify(A, T, Q):
    A = np.array(A, dtype=float)
    s = np.abs(A).max() or 1.0
    res = np.linalg.norm(A/s - Q @ (T/s) @ Q.T) / (np.linalg.norm(A/s) or 1)
    orth = np.linalg.norm(Q.T @ Q - np.eye(len(A)))
    return {"backward_error": res, "orthogonality_error": orth}

def balance(A):
    """Diagonal scaling by powers of 2: returns B = D^-1 A D and the diagonal d."""
    B = np.array(A, dtype=float)
    d = np.ones(len(B))
    changed = True
    while changed:
        changed = False
        for i in range(len(B)):
            c = np.abs(B[:, i]).sum() - abs(B[i, i])
            r = np.abs(B[i, :]).sum() - abs(B[i, i])
            if c == 0 or r == 0:
                continue
            f = 2.0 ** np.round((np.log2(r) - np.log2(c)) / 2)
            if c*f + r/f < 0.95*(c + r):
                B[:, i] *= f
                B[i, :] /= f
                d[i] *= f
                changed = True
    return B, d

def eigenpairs(A, shifts=2):
    """Balanced QR for eigenvalues, then inverse iteration for eigenvectors."""
    if np.iscomplexobj(A):
        raise ValueError("Matrix must be real")
    A = np.array(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1] or not np.isfinite(A).all():
        raise ValueError("Matrix must be square and finite")
    B, d = balance(A)
    values = eig_qr(B, shifts=shifts)[0]
    n = len(B)
    norm = np.linalg.norm(B) or 1.0
    V = np.zeros((n, n), dtype=complex)
    rng = np.random.default_rng(0)
    for j, lam in enumerate(values):
        M = B - (lam + 10*EPS*norm) * np.eye(n)
        x = rng.standard_normal(n) + 0j
        for _ in range(3):
            x = np.linalg.solve(M, x / np.linalg.norm(x))
            x /= np.abs(x).max()
        x = d * x
        V[:, j] = x / np.linalg.norm(x)
    A = np.array(A, dtype=float)
    res = np.linalg.norm(A @ V - V * values, axis=0) / (np.linalg.norm(A) or 1)
    return values, V, res
