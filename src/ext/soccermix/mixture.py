import os
import numpy as np
import pandas as pd
import tqdm

import scipy.stats as stats
import sklearn.cluster as cluster
from numpy.linalg import LinAlgError

RANDOM_STATE = int(os.environ.get("RANDOM_SEED", "814"))


def _to_2d_array(X):
    arr = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
    arr = np.asarray(arr, dtype=float)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def _weighted_var(x, w, eps=1e-6):
    x = np.asarray(x, dtype=float).reshape(-1)
    w = np.asarray(w, dtype=float).reshape(-1)
    total = w.sum() + 1e-12
    mean = float((w * x).sum() / total)
    var = float((w * (x - mean) ** 2).sum() / total)
    return mean, max(var, eps)


class MultiGauss:
    def init_responsibilities(X, weights, n_components):
        X = _to_2d_array(X)
        labels = cluster.KMeans(
            n_clusters=n_components,
            n_init=10,
            random_state=RANDOM_STATE,
        ).fit_predict(X, sample_weight=weights)
        resp = np.zeros((len(X), n_components))
        resp[np.arange(len(X)), labels] = 1.0
        return resp

    def fit(self, X, w):
        X = _to_2d_array(X)
        self.mean = np.average(X, weights=w, axis=0)
        self.cov = np.nan_to_num(np.cov(X.T, aweights=w), 0)
        if np.ndim(self.cov) == 0:
            self.cov = np.asarray([[float(self.cov)]])
        np.fill_diagonal(self.cov, self.cov.diagonal() + 1e-6)
        self._n_parameters = len(self.mean) + len(self.cov.flatten())
        return self

    def pdf(self, X):
        X = _to_2d_array(X)
        return np.nan_to_num(stats.multivariate_normal.pdf(X, mean=self.mean, cov=self.cov))


class Gauss:
    def init_responsibilities(X, weights, n_components):
        X = _to_2d_array(X).reshape(-1, 1)
        labels = cluster.KMeans(
            n_clusters=n_components,
            n_init=10,
            random_state=RANDOM_STATE,
        ).fit_predict(X, sample_weight=weights)
        resp = np.zeros((len(X), n_components))
        resp[np.arange(len(X)), labels] = 1.0
        return resp

    def fit(self, X, w):
        X = _to_2d_array(X).reshape(-1)
        self.mean, var = _weighted_var(X, w)
        self.std = np.sqrt(var) + 1e-6
        self._n_parameters = 2
        return self

    def pdf(self, X):
        X = _to_2d_array(X).reshape(-1)
        return np.nan_to_num(stats.norm.pdf(X, loc=self.mean, scale=self.std))


class Gaussian1D(Gauss):
    pass


class VonMises:
    def init_responsibilities(alpha, weights, n_components):
        alpha = _to_2d_array(alpha)
        feats = np.concatenate([np.sin(alpha[:, 0:1]), np.cos(alpha[:, 0:1])], axis=1)
        labels = cluster.KMeans(
            n_clusters=n_components,
            n_init=10,
            random_state=RANDOM_STATE,
        ).fit_predict(feats, sample_weight=weights)
        resp = np.zeros((len(alpha), n_components))
        resp[np.arange(len(alpha)), labels] = 1.0
        return resp

    def fit(self, alpha, w):
        alpha = _to_2d_array(alpha)[:, 0]
        sin = np.average(np.sin(alpha), weights=w)
        cos = np.average(np.cos(alpha), weights=w)
        self.loc = np.arctan2(sin, cos)
        R = min(float(np.sqrt(sin ** 2 + cos ** 2)), 0.99)
        self.kappa = (R * (2 - R ** 2) / (1 - R ** 2))
        self._n_parameters = 2
        return self

    def pdf(self, alpha):
        alpha = _to_2d_array(alpha)[:, 0]
        return np.nan_to_num(stats.vonmises.pdf(alpha, kappa=self.kappa, loc=self.loc).flatten())


class VonMisesGaussian1D:
    def init_responsibilities(X, weights, n_components):
        X = _to_2d_array(X)
        alpha = X[:, 0:1]
        y = X[:, 1:2]
        feats = np.concatenate([np.sin(alpha), np.cos(alpha), y], axis=1)
        labels = cluster.KMeans(
            n_clusters=n_components,
            n_init=10,
            random_state=RANDOM_STATE,
        ).fit_predict(feats, sample_weight=weights)
        resp = np.zeros((len(X), n_components))
        resp[np.arange(len(X)), labels] = 1.0
        return resp

    def fit(self, X, w):
        X = _to_2d_array(X)
        alpha, y = X[:, 0], X[:, 1]
        S = np.average(np.sin(alpha), weights=w)
        C = np.average(np.cos(alpha), weights=w)
        self.loc = np.arctan2(S, C)
        R = min(float(np.sqrt(S ** 2 + C ** 2)), 0.99)
        self.kappa = (R * (2 - R ** 2)) / (1 - R ** 2)
        self.mean_y, var_y = _weighted_var(y, w)
        self.std_y = np.sqrt(var_y) + 1e-6
        self._n_parameters = 4
        return self

    def pdf(self, X):
        X = _to_2d_array(X)
        alpha, y = X[:, 0], X[:, 1]
        vm_pdf = stats.vonmises.pdf(alpha, kappa=self.kappa, loc=self.loc)
        y_pdf = stats.norm.pdf(y, loc=self.mean_y, scale=self.std_y)
        return np.nan_to_num(vm_pdf * y_pdf).flatten()


class VonMisesLinearGaussian1D(VonMisesGaussian1D):
    def _design(self, alpha):
        return np.column_stack([np.ones_like(alpha), np.cos(alpha), np.sin(alpha)])

    def fit(self, X, w):
        X = _to_2d_array(X)
        alpha, y = X[:, 0], X[:, 1]
        S = np.average(np.sin(alpha), weights=w)
        C = np.average(np.cos(alpha), weights=w)
        self.loc = np.arctan2(S, C)
        R = min(float(np.sqrt(S ** 2 + C ** 2)), 0.99)
        self.kappa = (R * (2 - R ** 2)) / (1 - R ** 2)

        Z = self._design(alpha)
        XtWX = Z.T @ (w[:, None] * Z)
        XtWy = Z.T @ (w * y)
        try:
            self.B = np.linalg.solve(XtWX, XtWy)
        except LinAlgError:
            self.B = np.linalg.pinv(XtWX) @ XtWy
        e = y - Z @ self.B
        sigma2 = float((w * e ** 2).sum() / (w.sum() + 1e-12))
        self.std = np.sqrt(max(sigma2 if np.isfinite(sigma2) else 0.0, 1e-6)) + 1e-6
        self._n_parameters = 6
        return self

    def pdf(self, X):
        X = _to_2d_array(X)
        alpha, y = X[:, 0], X[:, 1]
        vm_pdf = stats.vonmises.pdf(alpha, kappa=self.kappa, loc=self.loc)
        mean = self._design(alpha) @ self.B
        y_pdf = stats.norm.pdf(y, loc=mean, scale=self.std)
        return np.nan_to_num(vm_pdf * y_pdf).flatten()


class VonMisesDiagGaussian2D:
    def init_responsibilities(X, weights, n_components):
        X = _to_2d_array(X)
        alpha = X[:, 0:1]
        y = X[:, 1:3]
        feats = np.concatenate([np.sin(alpha), np.cos(alpha), y], axis=1)
        labels = cluster.KMeans(
            n_clusters=n_components,
            n_init=10,
            random_state=RANDOM_STATE,
        ).fit_predict(feats, sample_weight=weights)
        resp = np.zeros((len(X), n_components))
        resp[np.arange(len(X)), labels] = 1.0
        return resp

    def fit(self, X, w):
        X = _to_2d_array(X)
        alpha, y1, y2 = X[:, 0], X[:, 1], X[:, 2]
        S = np.average(np.sin(alpha), weights=w)
        C = np.average(np.cos(alpha), weights=w)
        self.loc = np.arctan2(S, C)
        R = min(float(np.sqrt(S ** 2 + C ** 2)), 0.99)
        self.kappa = (R * (2 - R ** 2)) / (1 - R ** 2)
        self.mean_y1, var_y1 = _weighted_var(y1, w)
        self.mean_y2, var_y2 = _weighted_var(y2, w)
        self.std_y1 = np.sqrt(var_y1) + 1e-6
        self.std_y2 = np.sqrt(var_y2) + 1e-6
        self._n_parameters = 6
        return self

    def pdf(self, X):
        X = _to_2d_array(X)
        alpha, y1, y2 = X[:, 0], X[:, 1], X[:, 2]
        vm_pdf = stats.vonmises.pdf(alpha, kappa=self.kappa, loc=self.loc)
        y1_pdf = stats.norm.pdf(y1, loc=self.mean_y1, scale=self.std_y1)
        y2_pdf = stats.norm.pdf(y2, loc=self.mean_y2, scale=self.std_y2)
        return np.nan_to_num(vm_pdf * y1_pdf * y2_pdf).flatten()


class VonMisesLinearGaussian2D:
    def init_responsibilities(X, weights, n_components):
        X = _to_2d_array(X)
        alpha = X[:, 0:1]
        y = X[:, 1:3]
        feats = np.concatenate([np.sin(alpha), np.cos(alpha), y], axis=1)
        labels = cluster.KMeans(
            n_clusters=n_components,
            n_init=10,
            random_state=RANDOM_STATE,
        ).fit_predict(feats, sample_weight=weights)
        resp = np.zeros((len(X), n_components))
        resp[np.arange(len(X)), labels] = 1.0
        return resp

    def _design(self, alpha):
        return np.column_stack([np.ones_like(alpha), np.cos(alpha), np.sin(alpha)])

    def fit(self, X, w):
        X = _to_2d_array(X)
        alpha = X[:, 0]
        y = X[:, 1:3]
        S = np.average(np.sin(alpha), weights=w)
        C = np.average(np.cos(alpha), weights=w)
        self.loc = np.arctan2(S, C)
        R = min(float(np.sqrt(S ** 2 + C ** 2)), 0.99)
        self.kappa = (R * (2 - R ** 2)) / (1 - R ** 2)

        Z = self._design(alpha)
        XtWX = Z.T @ (w[:, None] * Z)
        XtWY = Z.T @ (w[:, None] * y)
        try:
            self.B = np.linalg.solve(XtWX, XtWY)
        except LinAlgError:
            self.B = np.linalg.pinv(XtWX) @ XtWY
        E = y - Z @ self.B
        Sigma = (E.T @ (w[:, None] * E)) / (w.sum() + 1e-12)
        Sigma = np.nan_to_num(Sigma, 0.0)
        Sigma = (Sigma + Sigma.T) * 0.5
        Sigma[np.diag_indices_from(Sigma)] += 1e-6
        self.Sigma = Sigma
        self._n_parameters = 11
        return self

    def pdf(self, X):
        X = _to_2d_array(X)
        alpha = X[:, 0]
        y = X[:, 1:3]
        vm_pdf = stats.vonmises.pdf(alpha, kappa=self.kappa, loc=self.loc)
        mean = self._design(alpha) @ self.B
        try:
            y_pdf = stats.multivariate_normal.pdf(y - mean, mean=[0, 0], cov=self.Sigma)
        except Exception:
            y_pdf = stats.multivariate_normal.pdf(y - mean, mean=[0, 0], cov=self.Sigma + 1e-6 * np.eye(2))
        return np.nan_to_num(vm_pdf * y_pdf).flatten()


class UnitDensity:
    def init_responsibilities(X, weights, n_components):
        if n_components != 1:
            raise ValueError("UnitDensity supports only one component")
        return np.ones((len(X), 1), dtype=float)

    def fit(self, X, w):
        self._n_parameters = 0
        return self

    def pdf(self, X):
        return np.ones(len(X), dtype=float)


class CategoricalModel:
    def __init__(self, tol=1e-6):
        self.tol = tol

    def fit(self, X, weights=None):
        arr = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
        arr = np.asarray(arr).reshape(-1)
        if weights is not None:
            w = np.asarray(weights).reshape(-1)
            arr = arr[w > self.tol]
        self.categories = sorted(pd.Series(arr).dropna().unique())
        return self

    def predict_proba(self, X, weights=None):
        arr = X.to_numpy() if hasattr(X, "to_numpy") else np.asarray(X)
        arr = np.asarray(arr).reshape(-1)
        if weights is None:
            weights = np.ones(len(arr), dtype=np.float32)
        mask = np.asarray(weights).reshape(-1) > self.tol
        cats = list(self.categories)
        data = np.column_stack([((arr == c) & mask).astype(np.float32) for c in cats])
        index = X.index if hasattr(X, "index") else None
        return pd.DataFrame(data, index=index, columns=[str(c) for c in cats])


class MixtureModel:
    def __init__(self, n_components, distribution=MultiGauss, max_iter=100, tol=1e-6):
        self.n_components = n_components
        self.distribution = distribution
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, weights=None, verbose=False):
        X_arr = _to_2d_array(X)
        if weights is None:
            weights = np.ones(len(X_arr), dtype=float)
        weights = np.asarray(weights, dtype=float).reshape(-1)
        pos = weights > self.tol
        X_arr = X_arr[pos]
        weights = weights[pos]

        self.weight_total = float(weights.sum())
        self.loglikelihood = -np.inf
        self.submodels = [self.distribution() for _ in range(self.n_components)]

        if len(X_arr) < self.n_components:
            return None

        responsibilities = self.distribution.init_responsibilities(X_arr, weights, self.n_components)
        total_resp = responsibilities.sum()
        if total_resp <= 0 or not np.isfinite(total_resp):
            return None
        self.priors = responsibilities.sum(axis=0) / total_resp
        if any(self.priors < self.tol):
            return None

        for i in range(self.n_components):
            self.submodels[i].fit(X_arr, weights * responsibilities[:, i])

        iterations = range(self.max_iter) if not verbose else tqdm.tqdm(range(self.max_iter))
        for self._n_iter in iterations:
            for i in range(self.n_components):
                responsibilities[:, i] = self.priors[i] * self.submodels[i].pdf(X_arr)

            denom = responsibilities.sum(axis=1)
            if os.environ.get("SOCCERMIX_STABLE_PREDICT", "1") == "1":
                valid = np.isfinite(denom) & (denom > 0)
                if not valid.all():
                    return None

            new_loglikelihood = (weights * np.log(denom)).sum()
            if new_loglikelihood > self.loglikelihood + self.tol:
                self.loglikelihood = new_loglikelihood
            else:
                break

            responsibilities /= denom[:, np.newaxis]
            self.priors = responsibilities.sum(axis=0) / responsibilities.sum()
            for i in range(self.n_components):
                self.submodels[i].fit(X_arr, weights * responsibilities[:, i])

        if np.isinf(self.loglikelihood) or not np.isfinite(self.loglikelihood):
            return None
        return self

    def predict_proba(self, X, weights=None):
        X_arr = _to_2d_array(X)
        out = np.zeros((len(X_arr), self.n_components))
        if weights is None:
            weights = np.ones(len(X_arr), dtype=float)
        weights = np.asarray(weights, dtype=float).reshape(-1)
        pos = weights > self.tol
        if not pos.any():
            return out

        X_pos = X_arr[pos]
        weights_pos = weights[pos]
        pdfs = np.vstack([m.pdf(X_pos) for m in self.submodels]).T
        resp = self.priors * pdfs
        denom = resp.sum(axis=1)

        if os.environ.get("SOCCERMIX_STABLE_PREDICT", "1") == "1":
            probs = np.zeros_like(resp, dtype=float)
            ok = np.isfinite(denom) & (denom > 0)
            probs[ok] = resp[ok] / denom[ok, np.newaxis]
            if (~ok).any():
                if self.n_components == 1:
                    probs[~ok, 0] = 1.0
                else:
                    pri = np.asarray(self.priors, dtype=float)
                    ps = pri.sum()
                    probs[~ok] = pri / ps if ps > 0 else np.ones(self.n_components) / self.n_components
        else:
            probs = resp / denom[:, np.newaxis]

        out[pos, :] = (weights_pos * probs.T).T
        return out

    def params(self):
        return [m.__dict__ for m in self.submodels]

    def _n_parameters(self):
        if not hasattr(self, "submodels") or not self.submodels:
            return 0
        return sum(m._n_parameters for m in self.submodels) - self.submodels[0]._n_parameters


def select_models_solo_bic(models):
    for m in models:
        n_eff = max(float(getattr(m, "weight_total", 0.0)), 2.0)
        m.solo_bic = np.log(n_eff) * m._n_parameters() - 2 * m.loglikelihood
    selected = []
    for name in set(m.name for m in models):
        selected.append(min([m for m in models if m.name == name], key=lambda m: m.solo_bic))
    return selected


def _select_model_X(model, X):
    feature_cols = getattr(model, "feature_cols", None)
    if feature_cols is not None:
        feature_cols = list(feature_cols)
        if len(feature_cols) == 0:
            index = X.index if hasattr(X, "index") else None
            return pd.DataFrame(index=index)
        if hasattr(X, "loc"):
            return X.loc[:, feature_cols]
        feature_idx = getattr(model, "feature_idx", None)
        if feature_idx is None:
            raise AttributeError(f"Model {getattr(model, 'name', None)} has feature_cols but no feature_idx")
        return _to_2d_array(X)[:, feature_idx]
    return X


def probabilities(models, X, W, dtd_partial=True):
    weights = []
    for model in models:
        X_model = _select_model_X(model, X)
        probs = model.predict_proba(X_model, W[model.name].values)
        cols = [f"{model.name}_{i}" for i in range(model.n_components)]
        weights.append(pd.DataFrame(probs, index=W.index, columns=cols))
    if len(weights) == 0:
        return pd.DataFrame(index=W.index)
    return pd.concat(weights, axis=1)
