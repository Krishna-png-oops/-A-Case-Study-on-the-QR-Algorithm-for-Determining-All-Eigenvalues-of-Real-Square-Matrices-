# QR Eigenvalue Lab
All eigenvalues of a real square matrix, from scratch, using the Francis double-shift QR algorithm.

## Run
    pip install -r requirements.txt
    pytest -q
    streamlit run app.py

## Method
1. Scale the matrix to avoid overflow.
2. Householder reduction to Hessenberg form.
3. Implicit double shift with bulge chasing (complex pairs in real arithmetic).
4. Deflation, plus exceptional shifts when progress stalls.
5. Result: real Schur form A = Q T Q^T.

## Verification
Backward error ||A - QTQ^T|| / ||A|| and orthogonality of Q. LAPACK is used only as a reference.
Repeated eigenvalues of defective matrices are very sensitive, so their values can differ
more than the backward error suggests.

## Extras
Optional multishift sweeps (several bulges per sweep), power-of-2 balancing and eigenvectors by inverse iteration
(the linear solve uses NumPy).

## Limits
Educational implementation. Multishift chases bulges one after another, without the tightly packed chain
or aggressive early deflation used by LAPACK. Balancing has no permutation step. Slower than LAPACK.
Convergence is tested but not proven for every matrix.

## Experiment
`python benchmark.py` compares shift counts, with and without simplified early deflation
(`eig_qr(A, shifts=4, aed=True)`), and saves benchmark.csv and benchmark.png.
It is a small study on random matrices, not new research.
