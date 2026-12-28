# virtual_map_zero.py
import numpy as np


class VirtualXdMap:
    """
    Bijection between (i, j, k), 0 <= k <= j < N, and Xd rows.
    k == j : first-part entry, feature = x[i,j] + 0,     target = y[i,j]
    k <  j : pair entry,       feature = x[i,j] + x[i,k], target = y[i,j]

    Row order per i: first-part j=0..N-1, then pairs j=1..N-1, k=0..j-1.
    This matches build_derivative_sum exactly.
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

        self._cell = {}
        for idx in range(self.n_xd):
            key = int(self.I[idx]) * N + int(self.J[idx])
            self._cell.setdefault(key, ([], []))
            self._cell[key][0].append(idx)
            self._cell[key][1].append(int(self.K[idx]))

    def xd_indices_for_cell(self, i, j):
        inds, ks = self._cell[int(i) * self.N + int(j)]
        return np.asarray(inds, dtype=np.int64), np.asarray(ks, dtype=np.int64)

    def feature(self, X, xd_idx):
        i, j, k = self.I[xd_idx], self.J[xd_idx], self.K[xd_idx]
        xk = 0.0 if k == j else X[i, k]
        return X[i, j] + xk

    def all_features(self, X):
        I, J, K = self.I, self.J, self.K
        xj = X[I, J]
        xk = np.where(K == J, 0.0, X[I, K])
        return xj + xk

    def all_targets(self, y):
        return y[self.I, self.J]