# virtual_map_zero.py
import numpy as np


class VirtualXdMap:
    """
    Index table t <-> (i, j, k), 0 <= k <= j < N, per-row enumeration:
        for i:  j = 0..N-1  (k = j, first part)
                j = 1..N-1, k = 0..j-1  (pairs)

    Stores ONLY the index arrays (I, J, K).  No feature or target arrays are
    materialized; features and targets are recovered from (X, y) on demand.
    """

    def __init__(self, M, N):
        self.M, self.N = M, N
        I, J, K = [], [], []
        for i in range(M):
            for j in range(N):
                I.append(i); J.append(j); K.append(j)
            for j in range(1, N):
                for k in range(j):
                    I.append(i); J.append(j); K.append(k)
        self.I = np.asarray(I, dtype=np.int64)
        self.J = np.asarray(J, dtype=np.int64)
        self.K = np.asarray(K, dtype=np.int64)
        self.n_xd = len(self.I)

    def feature(self, X, t):
        """Scalar feature of entry t, computed from X on demand."""
        i, j, k = self.I[t], self.J[t], self.K[t]
        xj = X[i, j]
        return xj if k == j else xj + X[i, k]

    def target(self, y, t):
        """Target of entry t, computed from y on demand."""
        return y[self.I[t], self.J[t]]

    def features(self, X, idx=None):
        """
        Features for the given index array `idx` (or all entries if None),
        computed from X.  Returns float32.
        """
        if idx is None:
            idx = slice(None)
        I, J, K = self.I[idx], self.J[idx], self.K[idx]
        xj = X[I, J]
        xk = np.where(K == J, np.float32(0.0), X[I, K])
        return (xj + xk).astype(np.float32)

    def targets(self, y, idx=None):
        if idx is None:
            idx = slice(None)
        return y[self.I[idx], self.J[idx]]