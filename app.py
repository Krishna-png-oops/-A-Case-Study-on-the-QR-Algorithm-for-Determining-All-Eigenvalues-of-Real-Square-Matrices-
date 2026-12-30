import numpy as np, pandas as pd, streamlit as st
import matplotlib.pyplot as plt
from qr_eigen import eig_qr, eigenpairs, verify

st.title("QR Eigenvalue Lab")
st.caption("Francis double-shift QR, checked against LAPACK (through NumPy)")
examples = {"Symmetric": "4 1 0\n1 3 1\n0 1 2", "Stuck for basic QR": "0 1\n1 0",
            "Complex pair": "0 -1\n1 0", "Cyclic": "0 0 1\n1 0 0\n0 1 0",
            "Defective": "2 1 0\n0 2 1\n0 0 2"}
pick = st.selectbox("Example", list(examples))
text = st.text_area("Matrix (one row per line)", examples[pick], height=150)
shifts = st.select_slider("Shifts per sweep (used for larger matrices)", [2, 4, 6, 8])
try:
    A = np.array([[float(x) for x in r.replace(",", " ").split()]
                  for r in text.strip().splitlines()])
    if len(A) > 100:
        raise ValueError("Use 100 rows or fewer")
    vals, T, Q, history = eig_qr(A, shifts=shifts)
    bvals, V, res = eigenpairs(A, shifts=shifts)
except (ValueError, RuntimeError, np.linalg.LinAlgError) as e:
    st.error(f"Cannot solve: {e}")
    st.stop()
ref = np.linalg.eigvals(A)
st.subheader("Eigenvalues")
st.dataframe(pd.DataFrame({"Real": vals.real, "Imaginary": vals.imag}))
c = verify(A, T, Q)
a, b, d = st.columns(3)
a.metric("Backward error", f"{c['backward_error']:.1e}")
b.metric("Orthogonality error", f"{c['orthogonality_error']:.1e}")
d.metric("QR sweeps", len(history))
fig, ax = plt.subplots()
ax.scatter(ref.real, ref.imag, s=120, facecolors="none", edgecolors="C1", label="LAPACK")
ax.scatter(vals.real, vals.imag, marker="x", label="Ours")
ax.set_xlabel("Real"); ax.set_ylabel("Imaginary"); ax.legend()
st.pyplot(fig)
if history:
    st.subheader("Convergence (last active subdiagonal)")
    st.line_chart([np.log10(h[1] + 1e-17) for h in history])
st.subheader("Real Schur form T")
st.dataframe(pd.DataFrame(T))
st.subheader("Eigenvectors (one per column, with balancing)")
st.dataframe(pd.DataFrame(V.astype(str), columns=[f"{v:.4g}" + f" #{i+1}" for i, v in enumerate(bvals)]))
st.write(f"Largest residual of Av = λv: {res.max():.1e}")
