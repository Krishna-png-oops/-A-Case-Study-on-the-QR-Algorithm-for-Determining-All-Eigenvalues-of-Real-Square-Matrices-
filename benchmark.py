import time
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from qr_eigen import eig_qr, verify

rows = []
for n in (50, 100, 200):
    for trial in range(3):
        A = np.random.default_rng(trial).standard_normal((n, n))
        for shifts in (2, 4, 6, 8):
            for aed in (False, True):
                t = time.perf_counter()
                _, T, Q, history = eig_qr(A, shifts=shifts, aed=aed)
                rows.append(dict(n=n, shifts=shifts, aed=aed, seconds=time.perf_counter() - t,
                                 sweeps=len(history), error=verify(A, T, Q)["backward_error"]))
        t = time.perf_counter(); np.linalg.eigvals(A)
        rows.append(dict(n=n, shifts="NumPy", aed=False, seconds=time.perf_counter() - t))
table = pd.DataFrame(rows).astype({"shifts": str}).groupby(["n", "shifts", "aed"]).mean()
print(table.to_string())
table.to_csv("benchmark.csv")
table.loc[200].drop("NumPy")["seconds"].unstack().plot.bar()
plt.ylabel("Seconds (size 200)"); plt.tight_layout(); plt.savefig("benchmark.png")
