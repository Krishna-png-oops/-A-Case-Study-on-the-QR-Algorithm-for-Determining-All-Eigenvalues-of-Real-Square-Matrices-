import numpy as np, pytest
from qr_eigen import eig_qr, verify

rng = np.random.default_rng(0)
def perm(n): return np.roll(np.eye(n), 1, axis=0)
CASES = {
  "swap": [[0,1],[1,0]], "rotation": [[0,-1],[1,0]], "zero": np.zeros((4,4)),
  "one": [[7]], "identity": np.eye(5), "jordan": [[2,1,0],[0,2,1],[0,0,2]],
  "perm3": perm(3), "perm4": perm(4), "perm10": perm(10),
  "huge": 1e200*rng.standard_normal((6,6)), "tiny": 1e-200*rng.standard_normal((6,6)),
  **{f"random{n}": rng.standard_normal((n,n)) for n in (3,5,10,30,60)},
  **{f"integer{i}": rng.integers(-2,3,(6,6)) for i in range(40)},
}

@pytest.mark.parametrize("name", CASES)
def test_schur(name):
    A = np.array(CASES[name], dtype=float)
    vals, T, Q, _ = eig_qr(A)
    c = verify(A, T, Q)
    assert len(vals) == len(A)
    assert c["backward_error"] < 1e-12 and c["orthogonality_error"] < 1e-12
    assert np.allclose(np.tril(T, -2), 0)

def test_symmetric_matches_lapack():
    B = rng.standard_normal((20,20)); A = B + B.T
    assert np.allclose(np.sort(eig_qr(A)[0].real), np.linalg.eigvalsh(A))

@pytest.mark.parametrize("bad", [[[1,2]], [[np.nan]], [[1j]]])
def test_bad_input(bad):
    with pytest.raises(ValueError): eig_qr(bad)

from qr_eigen import eigenpairs

@pytest.mark.parametrize("shifts", [4, 6, 8])
@pytest.mark.parametrize("n", [20, 60, 120])
def test_multishift(n, shifts):
    A = rng.standard_normal((n, n))
    vals, T, Q, _ = eig_qr(A, shifts=shifts)
    assert len(vals) == n and verify(A, T, Q)["backward_error"] < 1e-12

@pytest.mark.parametrize("name", [k for k in CASES if k not in ("huge", "tiny")])
def test_eigenvectors(name):
    assert eigenpairs(CASES[name])[2].max() < 1e-10

def test_badly_scaled():
    A = [[1, 1e8], [1e-8, 1]]
    assert np.allclose(np.sort(eigenpairs(A)[0].real), [0, 2])

@pytest.mark.parametrize("shifts", [2, 6])
@pytest.mark.parametrize("n", [30, 80, 150])
def test_early_deflation(n, shifts):
    for A in (rng.standard_normal((n, n)), np.roll(np.eye(n), 1, axis=0),
              rng.integers(-1, 2, (n, n))):
        vals, T, Q, _ = eig_qr(A, shifts=shifts, aed=True)
        c = verify(A, T, Q)
        assert len(vals) == n and c["backward_error"] < 1e-12
        assert c["orthogonality_error"] < 1e-11
