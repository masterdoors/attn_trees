# deriv_tree_scalar.py
import numpy as np
from virtual_map_zero import VirtualXdMap


# deriv_tree_scalar.py
import numpy as np
from virtual_map_zero import VirtualXdMap


class ScalarDerivTree:
    """
    Regression tree on the scalar Xd:
        Xd[t] = x[i,j] + (0 if k==j else x[i,k]),  t <-> (i,j,k), 0<=k<=j<N
        yd[t] = y[i,j]
    Every Xd row has one scalar feature, no NaNs; every split routes every
    row in the node by that scalar.

    Matches sklearn.tree.DecisionTreeRegressor on (Xd, yd) bit-for-bit:
    sklearn's Cython tree stores features and thresholds as float32
    (DTYPE_t = np.float32), so we cast features and midpoints to float32
    before the threshold sweep and store float32-rounded thresholds.
    """

    def __init__(self, max_depth=None, min_samples_leaf=1,
                 min_samples_split=2, random_state=0):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.random_state = random_state

    def fit(self, X, y):
        self.X_ = np.asarray(X, float)
        self.y_ = np.asarray(y, float)
        M, N = self.X_.shape
        self.vmap_ = VirtualXdMap(M, N)
        self.feat_ = self.vmap_.all_features(self.X_).astype(np.float32)  # float32, like sklearn
        self.yv_ = self.vmap_.all_targets(self.y_).astype(np.float64)
        all_idx = np.arange(self.vmap_.n_xd)
        self.tree_ = self._build(all_idx, 0)
        return self

    def _mse(self, idx):
        if idx.size == 0:
            return 0.0, 0.0
        v = self.yv_[idx]
        mu = v.mean()
        return float(idx.size), float(((v - mu) ** 2).mean())

    def _build(self, idx, depth):
        n, mse = self._mse(idx)
        if (self.max_depth is not None and depth >= self.max_depth) \
                or n < self.min_samples_split:
            return {'leaf': True,
                    'value': float(self.yv_[idx].mean()) if idx.size else 0.0}

        v = self.feat_[idx]                       # float32 feature values
        u = np.unique(v)
        if u.size <= 1:
            return {'leaf': True,
                    'value': float(self.yv_[idx].mean()) if idx.size else 0.0}

        # sklearn: split positions where consecutive float32 values differ
        # by more than FEATURE_THRESHOLD (1e-7); midpoint stored as float32.
        FEATURE_THRESHOLD = np.float32(1e-7)
        # sort once
        order = np.argsort(v, kind='mergesort')
        vs = v[order]
        diff = vs[1:] - vs[:-1]
        split_pos = np.nonzero(diff > FEATURE_THRESHOLD)[0] + 1

        best = None  # (gain, thr_float32, L_idx, R_idx)
        for p in split_pos:
            t = np.float32(0.5 * (vs[p - 1] + vs[p]))     # float32 midpoint
            L = idx[order[:p]]
            R = idx[order[p:]]
            if L.size < self.min_samples_leaf or R.size < self.min_samples_leaf:
                continue
            nL, mL = self._mse(L)
            nR, mR = self._mse(R)
            if nL == 0 or nR == 0:
                continue
            gain = mse - (nL / n) * mL - (nR / n) * mR
            if best is None or gain > best[0]:            # strict >, same tie-break
                best = (gain, float(t), L, R)

        if best is None or best[0] <= 1e-12:
            return {'leaf': True,
                    'value': float(self.yv_[idx].mean()) if idx.size else 0.0}

        _, t, L, R = best
        return {'leaf': False, 'thr': t,
                'left':  self._build(L, depth + 1),
                'right': self._build(R, depth + 1)}

    def predict_xd(self, X):
        X = np.asarray(X, float)
        vmap = VirtualXdMap(*X.shape)
        feat = vmap.all_features(X).astype(np.float32)     # float32, like sklearn
        out = np.empty(vmap.n_xd, dtype=np.float64)
        for t in range(vmap.n_xd):
            node = self.tree_
            while not node['leaf']:
                node = node['left'] if feat[t] <= node['thr'] else node['right']
            out[t] = node['value']
        return out

    def get_depth(self):
        # number of splits on longest root-to-leaf path (matches sklearn)
        def _d(nd):
            return 0 if nd['leaf'] else 1 + max(_d(nd['left']), _d(nd['right']))
        return _d(self.tree_)

    def get_n_leaves(self):
        def _c(nd):
            return 1 if nd['leaf'] else _c(nd['left']) + _c(nd['right'])
        return _c(self.tree_)
    
import numpy as np
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error

from build_derivative_zero import build_derivative_sum


def make_seq_labeling_dataset(M=200, N=6, seed=0):
    rng = np.random.default_rng(seed)
    sig = rng.normal(size=M + N + 1)
    X = np.stack([sig[i:i + N] for i in range(M)], axis=0)
    y = np.stack([sig[i + 1:i + 1 + N] for i in range(M)], axis=0)
    return X.astype(float), y.astype(float)


def main():
    X, y = make_seq_labeling_dataset()
    print(f"X.shape={X.shape},  Xd rows = {X.size * (X.shape[1] + 1) // 2}")

    Xd, yd = build_derivative_sum(X, y)

    our = ScalarDerivTree(max_depth=4, min_samples_leaf=1,
                          min_samples_split=2, random_state=0).fit(X, y)
    sk = DecisionTreeRegressor(max_depth=4, min_samples_leaf=1,
                               min_samples_split=2, random_state=0).fit(Xd, yd)

    pred_sk = sk.predict(Xd)
    pred_our = our.predict_xd(X)

    mse_sk = mean_squared_error(yd, pred_sk)
    mse_our = mean_squared_error(yd, pred_our)
    max_abs = float(np.max(np.abs(pred_sk - pred_our)))
    n_diff = int(np.sum(np.abs(pred_sk - pred_our) > 1e-8))

    print(f"sklearn MSE={mse_sk:.12f}  ours MSE={mse_our:.12f}")
    print(f"max|Δ|={max_abs:.3e}   #diff={n_diff}/{len(yd)}")
    print(f"leaves: sklearn={sk.get_n_leaves()} ours={our.get_n_leaves()}")
    print(f"depths: sklearn={sk.get_depth()}   ours={our.get_depth()}")

    def sk_tree_to_dict(t):
        """Convert sklearn tree to nested dict for comparison."""
        def rec(node):
            if t.children_left[node] == -1:
                return {'leaf': True, 'value': float(t.value[node, 0, 0])}
            return {'leaf': False,
                    'thr': float(t.threshold[node]),
                    'left': rec(t.children_left[node]),
                    'right': rec(t.children_right[node])}
        return rec(0)

    sk_d = sk_tree_to_dict(sk.tree_)
    our_d = our.tree_

    def compare(a, b, path="root"):
        if a['leaf'] and b['leaf']:
            if abs(a['value'] - b['value']) > 1e-8:
                print(f"{path}: LEAF VALUE DIFF sk={a['value']} ours={b['value']}")
            return
        if a['leaf'] != b['leaf']:
            print(f"{path}: LEAF/SPLIT MISMATCH sk_leaf={a['leaf']} our_leaf={b['leaf']}")
            return
        if abs(a['thr'] - b['thr']) > 1e-8:
            print(f"{path}: THRESHOLD DIFF sk={a['thr']} ours={b['thr']}")
        compare(a['left'], b['left'], path + ".L")
        compare(a['right'], b['right'], path + ".R")

    compare(sk_d, our_d)


if __name__ == "__main__":
    main()    