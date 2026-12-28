# build_derivative_zero.py
import numpy as np


def build_derivative_sum(X, y):
    """
    Build the derivative dataset (Xd, yd) explicitly.

    X, y : (M, N) float arrays.

    Xd row for tag (i, j, k), 0 <= k <= j < N:
        feature = x[i, j] + (0.0 if k == j else x[i, k])
        target  = y[i, j]

    k == j  -> first-part entry  (feature = x[i,j], target = y[i,j])
    k <  j  -> pair entry        (feature = x[i,j] + x[i,k], target = y[i,j])

    Row order per i:
        first-part  j = 0..N-1
        then pairs  j = 1..N-1,  k = 0..j-1

    This order matches VirtualXdMap exactly, so
        Xd[t], yd[t]  <->  (vmap.I[t], vmap.J[t], vmap.K[t]).

    Returns
    -------
    Xd : (n_xd, 1) float64
    yd : (n_xd,)   float64
    with n_xd = M * N * (N + 1) // 2.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if X.ndim != 2 or y.shape != X.shape:
        raise ValueError(f"X and y must be 2-D with the same shape; "
                         f"got {X.shape} and {y.shape}")
    M, N = X.shape

    fx = []
    fy = []
    for i in range(M):
        # first part: k == j, second operand zero
        for j in range(N):
            fx.append(X[i, j])
            fy.append(y[i, j])
        # second part: k < j
        for j in range(1, N):
            for k in range(j):
                fx.append(X[i, j] + X[i, k])
                fy.append(y[i, j])

    Xd = np.asarray(fx, dtype=np.float64).reshape(-1, 1)
    yd = np.asarray(fy, dtype=np.float64)
    return Xd, yd