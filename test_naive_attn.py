# deriv_tree_concat.py
import numpy as np


def decode_entries(t_idx, N, r):
    """
    Vectorized decode of entry index t -> (I, J, K) in canonical order:
      per row i, r = N(N+1)//2 entries:
        u = 0..N-1        -> first-part   (j = u, k = u)
        u = N..r-1        -> pairs         (j, k) with 1 <= j <= N-1, k < j
    Exact integer arithmetic: divmod + isqrt-via-sqrt with boundary fixes.
    """
    t = np.asarray(t_idx, dtype=np.int64)
    i = t // r
    u = t - i * r
    first = u < N
    J = np.where(first, u, 0)
    K = np.where(first, u, 0)
    nf = ~first
    if np.any(nf):
        m = u[nf] - N
        j = (np.sqrt(8.0 * m + 1.0).astype(np.int64) + 1) // 2
        j = np.where(j * (j - 1) // 2 > m, j - 1, j)
        j = np.where((j + 1) * j // 2 <= m, j + 1, j)
        k = m - j * (j - 1) // 2
        J[nf] = j
        K[nf] = k
    return i, J, K


class ConcatDerivTree:
    """
    Regression tree on the concatenation-model derivative dataset

        entry t <-> (i, j, k), 0 <= k <= j < N
        feature(t) = [ x[i,j] ; (x[i,k] if k < j else 0_F) ]   in R^{2F}
        target(t)  = y[i,j]

    Samples are entries (Reading 1, unweighted MSE), matching
    sklearn.tree.DecisionTreeRegressor on the materialized Xd of shape
    (n_xd, 2F) built by stacking x[i,j] and (x[i,k] or 0) per entry.

    Lazy: only Xt = X.reshape(M*N, F) and yt = y.reshape(-1) are kept;
    (i,j,k) decoded by arithmetic; per-coordinate feature values selected
    from Xt (first half) or Xt at second-operand index (second half,
    zeroed for first-part entries).  No Xd, no yd, no index table.

    Split search: for each candidate coordinate d in [0, 2F):
      - d <  F : v = Xt[i*N + j, d]                   (first operand)
      - d >= F : v = Xt[i*N + k, d-F]  if k < j else 0 (second operand)
      sort v, prefix-sum sweep on y in sorted order,
      keep best (d, theta, gain).
    Children partitioned by the winner coordinate's mask.

    float32 features/thresholds, squared_error, strict '>' tie-break,
    FEATURE_THRESHOLD = 1e-7 — matches sklearn bit-for-bit.
    """

    FEATURE_THRESHOLD = np.float32(1e-7)

    def __init__(self, max_depth=None, min_samples_leaf=1,
                 min_samples_split=2, max_features=None, random_state=0):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.random_state = random_state

    # ---------- fit ----------

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        if X.ndim != 2 or y.shape != X.shape:
            raise ValueError("X, y must be 2-D with the same shape")
        M, N = X.shape
        self.M_, self.N_, self.F_ = M, N, X.shape[1]  # F = 1 for scalar features
        # NOTE: X here is (M, N) for scalar features; for vector features
        # pass X as (M, N, F) and set self.F_ accordingly (see comment at end).
        self.r_ = N * (N + 1) // 2
        self.Xt_ = X.reshape(-1).astype(np.float32)   # length M*N (scalar) or M*N*F
        self.yt_ = y.reshape(-1).astype(np.float64)
        self.rng_ = np.random.default_rng(self.random_state)
        n_xd = M * self.r_
        self.tree_ = self._build(np.arange(n_xd, dtype=np.int64), 0)
        return self

    # ---------- per-node feature vector for one coordinate ----------

    def _feat_coord(self, I, J, K, d):
        """
        Coordinate d of the concatenated feature for the node's entries.
        Scalar-feature setting (F = 1): d in {0, 1}.
          d = 0: first operand  Xt[i*N + j]
          d = 1: second operand Xt[i*N + k] if k<j else 0
        """
        N = self.N_
        base = I * N
        if d == 0:
            return self.Xt_[base + J]
        # d == 1: second operand, zero for first-part (k == j)
        xk = self.Xt_[base + K]
        return np.where(K == J, np.float32(0.0), xk)

    def _targets(self, I, J):
        return self.yt_[I * self.N_ + J]

    # ---------- build ----------

    def _build(self, t_idx, depth):
        n = t_idx.size
        I, J, K = decode_entries(t_idx, self.N_, self.r_)
        yv = self._targets(I, J)

        mu = float(yv.mean())
        mse = float(((yv - mu) ** 2).mean())

        if (self.max_depth is not None and depth >= self.max_depth) \
                or n < self.min_samples_split or n <= 1:
            return {'leaf': True, 'value': mu}

        # candidate coordinates: 0..2F-1
        n_coords = 2 * self.F_
        if self.max_features is None or self.max_features >= n_coords:
            coords = range(n_coords)
        else:
            coords = self.rng_.choice(n_coords, size=self.max_features, replace=False)

        best = None  # (gain, d*, theta*, order*, p*)
        for d in coords:
            v = self._feat_coord(I, J, K, d).astype(np.float32)
            if v.size <= 1 or np.all(v == v[0]):
                continue
            order = np.argsort(v, kind='mergesort')
            vs = v[order]
            diff = vs[1:] - vs[:-1]
            split_pos = np.nonzero(diff > self.FEATURE_THRESHOLD)[0] + 1
            if split_pos.size == 0:
                continue

            ys = yv[order]
            cs = np.empty(n + 1, dtype=np.float64); cs[0] = 0.0
            cs2 = np.empty(n + 1, dtype=np.float64); cs2[0] = 0.0
            np.cumsum(ys, out=cs[1:])
            np.cumsum(ys * ys, out=cs2[1:])
            S, S2 = cs[-1], cs2[-1]

            for p in split_pos:
                nL, nR = int(p), n - int(p)
                if nL < self.min_samples_leaf or nR < self.min_samples_leaf:
                    continue
                sL, s2L = cs[p], cs2[p]
                sR, s2R = S - sL, S2 - s2L
                mL = s2L / nL - (sL / nL) ** 2
                mR = s2R / nR - (sR / nR) ** 2
                gain = mse - (nL / n) * mL - (nR / n) * mR
                if best is None or gain > best[0]:
                    t = np.float32((vs[p - 1] + vs[p]) * np.float32(0.5))
                    best = (gain, int(d), float(t), int(p))

        if best is None or best[0] <= 1e-12:
            return {'leaf': True, 'value': mu}

        _, d_star, theta_star, p_star = best
        order = np.argsort(self._feat_coord(I, J, K, d_star).astype(np.float32),
                           kind='mergesort')
        L = t_idx[order[:p_star]]
        R = t_idx[order[p_star:]]
        return {'leaf': False, 'd': d_star, 'thr': theta_star,
                'left':  self._build(L, depth + 1),
                'right': self._build(R, depth + 1)}

    # ---------- predict ----------

    def predict_xd(self, X):
        """
        Predict every derivative entry for X, canonical order.
        Returns length M' * N(N+1)//2 in the same order as build_derivative.
        """
        X = np.asarray(X, dtype=np.float64)
        M2, N = X.shape
        assert N == self.N_
        r = self.r_
        Xt2 = X.reshape(-1).astype(np.float32)
        n_xd = M2 * r
        t_idx = np.arange(n_xd, dtype=np.int64)
        I, J, K = decode_entries(t_idx, N, r)
        base = I * N

        # precompute both coordinate values for each entry
        v0 = Xt2[base + J]
        v1 = np.where(K == J, np.float32(0.0), Xt2[base + K])

        out = np.empty(n_xd, dtype=np.float64)
        for s in range(n_xd):
            node = self.tree_
            while not node['leaf']:
                d = node['d']
                f = v0[s] if d == 0 else v1[s]
                node = node['left'] if f <= node['thr'] else node['right']
            out[s] = node['value']
        return out

    # ---------- introspection ----------

    def get_depth(self):
        def _d(nd):
            return 0 if nd['leaf'] else 1 + max(_d(nd['left']), _d(nd['right']))
        return _d(self.tree_)

    def get_n_leaves(self):
        def _c(nd):
            return 1 if nd['leaf'] else _c(nd['left']) + _c(nd['right'])
        return _c(self.tree_)
        
# test_concat.py
import numpy as np
from sklearn.tree import DecisionTreeRegressor



def build_concat_xd(X, y):
    """Materialize concatenated Xd: (n_xd, 2), yd: (n_xd,)."""
    M, N = X.shape
    fx, fy = [], []
    for i in range(M):
        for j in range(N):
            fx.append([X[i, j], 0.0]); fy.append(y[i, j])
        for j in range(1, N):
            for k in range(j):
                fx.append([X[i, j], X[i, k]]); fy.append(y[i, j])
    return (np.asarray(fx, dtype=np.float32),
            np.asarray(fy, dtype=np.float64))


def make_dataset(M=200, N=6, seed=0):
    rng = np.random.default_rng(seed)
    sig = rng.normal(size=M + N + 1)
    X = np.stack([sig[i:i + N] for i in range(M)]).astype(float)
    y = np.stack([sig[i + 1:i + 1 + N] for i in range(M)]).astype(float)
    return X, y


def main():
    X, y = make_dataset()
    Xd, yd = build_concat_xd(X, y)
    print(f"X.shape={X.shape}  Xd.shape={Xd.shape}")

    sk = DecisionTreeRegressor(max_depth=4, min_samples_leaf=1,
                               min_samples_split=2, random_state=0).fit(Xd, yd)
    our = ConcatDerivTree(max_depth=4, min_samples_leaf=1,
                          min_samples_split=2, random_state=0).fit(X, y)

    p1 = sk.predict(Xd); p2 = our.predict_xd(X)
    d = float(np.max(np.abs(p1 - p2)))
    nd = int(np.sum(np.abs(p1 - p2) > 1e-8))
    print(f"max|Δ|={d:.3e}  #diff={nd}/{len(yd)}")
    print(f"leaves: sk={sk.get_n_leaves()} our={our.get_n_leaves()}")
    print(f"depths: sk={sk.get_depth()} our={our.get_depth()}")
    assert nd == 0 and d < 1e-8
    assert sk.get_n_leaves() == our.get_n_leaves()
    assert sk.get_depth() == our.get_depth()
    print("EQUIVALENCE OK (concatenation model)")


if __name__ == "__main__":
    main()