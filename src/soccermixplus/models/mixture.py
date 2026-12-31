import multiprocessing as mp
import os
import warnings

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits
from tqdm import tqdm

from src.ext.soccermix import mixture

from ..data import NEXT_FAMILIES, add_training_noise
from ..style import ActionEmbeddings

FEATURES = {
    "location": [],
    "direction": ["alpha"],
    "direction_distance": ["alpha", "logd"],
    "direction_distance_tempo": ["alpha", "logd", "logt"],
}

DENSITIES = {
    "conditional": {
        "direction": mixture.VonMises,
        "direction_distance": mixture.VonMisesLinearGaussian1D,
        "direction_distance_tempo": mixture.VonMisesLinearGaussian2D,
    },
    "factorized": {
        "direction": mixture.VonMises,
        "direction_distance": mixture.VonMisesGaussian1D,
        "direction_distance_tempo": mixture.VonMisesDiagGaussian2D,
    },
}

EPSILON = 1e-6
OUTLIER_WEIGHT = 1e-4
OUTLIER_MIN_ACTIONS = 10


class HierarchicalMixture:
    def __init__(
        self,
        action_groups,
        density="conditional",
        tempo="context_adjusted",
        tempo_zones=(2, 2),
        receival_split=True,
        outlier_filter=True,
        location_components=20,
        extended_location_components=None,
        dynamic_components=20,
        training_noise=1.0,
        seed=814,
        workers=None,
    ):
        self.groups = {action: group for group, actions in action_groups.items() for action in actions}
        self.density = density
        self.tempo = tempo
        self.tempo_zones = tuple(tempo_zones)
        self.receival_split = receival_split
        self.outlier_filter = outlier_filter
        self.location_components = location_components
        self.extended_location_components = dict(extended_location_components or {})
        self.dynamic_components = dynamic_components
        self.training_noise = training_noise
        self.seed = seed
        self.workers = workers or os.cpu_count()

    @property
    def prototypes(self):
        return [f"{name}_{i}" for name, model in self.dynamic_models.items() for i in range(model.n_components)]

    def fit(self, season):
        actions = add_training_noise(season.actions, self.seed, self.training_noise)
        self.location_filters, self.dynamic_filters, self.scalers = {}, {}, {}
        positions = actions[["x", "y"]].to_numpy(float)
        self._fit_tempo(actions)
        features = self._features(actions)
        self._fit_scalers(features)

        spatial = {}
        for action, rows in self._spatial_rows(actions, positions, fit=True):
            limit = self.extended_location_components.get(action, self.location_components)
            spatial[action] = (mixture.MultiGauss, positions[rows], np.ones(len(rows)), limit)
        self.location_models = self._fit_mixtures(spatial, "location")

        dynamic, parents = {}, {}
        for name, group, rows, weights in self._parents(actions, positions, features, fit=True):
            parents[name] = group
            if group != "location":
                density = DENSITIES[self.density][group]
                dynamic[name] = (density, features[rows, : len(FEATURES[group])], weights, self.dynamic_components)
        fitted = self._fit_mixtures(dynamic, "dynamics")
        self.dynamic_models = {name: fitted.get(name) or unit_mixture(name) for name in parents}
        for name, model in fitted.items():
            model.feature_cols = FEATURES[parents[name]]
        return self

    def embed(self, season):
        return ActionEmbeddings(self.transform(season.actions))

    def transform(self, actions):
        positions = actions[["x", "y"]].to_numpy(float)
        features = self._features(actions)
        sizes = [model.n_components for model in self.dynamic_models.values()]
        offsets = dict(zip(self.dynamic_models, np.cumsum([0, *sizes])))

        blocks = []
        for name, group, rows, weights in self._parents(actions, positions, features, fit=False):
            if name in self.dynamic_models:
                model = self.dynamic_models[name]
                memberships = model.predict_proba(features[rows, : len(model.feature_cols)], weights)
                row, column = np.nonzero(memberships)
                blocks.append((memberships[row, column], rows[row], offsets[name] + column))
        values, rows, columns = map(np.concatenate, zip(*blocks))
        return sparse.csr_matrix((values, (rows, columns)), shape=(len(actions), sum(sizes)))

    # Features
    def _features(self, actions):
        log_distance = np.log(np.maximum(actions["distance"].to_numpy(float), EPSILON))
        log_tempo = np.log(np.maximum(actions["tempo"].to_numpy(float), EPSILON))
        if self.tempo == "context_adjusted":
            reference = self.tempo_reference.reindex(self._context(actions)).to_numpy(float)
            log_tempo -= np.where(np.isfinite(reference), reference, self.tempo_median)
        return np.column_stack([actions["angle"].to_numpy(float), log_distance, log_tempo])

    def _fit_tempo(self, actions):
        if self.tempo == "context_adjusted":
            log_tempo = np.log(np.maximum(actions["tempo"].to_numpy(float), EPSILON))
            context = self._context(actions)
            self.tempo_reference = pd.Series(log_tempo, index=context).groupby(level=context.names).median()
            self.tempo_median = float(np.median(log_tempo))

    def _context(self, actions):
        zones = []
        for column, length, bins in zip(("x", "y"), (105.0, 68.0), self.tempo_zones):
            position = actions[column].to_numpy(float).clip(0.0, length)
            zones.append(np.minimum((position / (length / bins)).astype(int), bins - 1))
        names = ["type_name", "next_family", "zone_x", "zone_y"]
        return pd.MultiIndex.from_arrays([actions["type_name"], actions["next_family"], *zones], names=names)

    # Outlier filtering
    def _fit_scalers(self, features):
        for group in ("direction_distance", "direction_distance_tempo"):
            self.scalers[group] = RobustScaler().fit(circular_linear(features, group))

    def _filter_dynamics(self, name, group, features, rows, weights, fit):
        if not self.outlier_filter or group not in self.scalers:
            return rows, weights
        candidates = np.flatnonzero(weights > OUTLIER_WEIGHT)
        if len(candidates):
            points = self.scalers[group].transform(circular_linear(features[rows[candidates]], group))
            if fit and len(points) >= OUTLIER_MIN_ACTIONS:
                self.dynamic_filters[name] = fit_outlier_filter(points)
            if name in self.dynamic_filters:
                candidates = candidates[self.dynamic_filters[name].predict(points) == 1]
        if name in self.dynamic_filters:
            return rows[candidates], weights[candidates]
        return rows, weights

    # Hierarchy
    def _spatial_rows(self, actions, positions, fit):
        types = actions["type_name"].to_numpy()
        for action in sorted(set(types)) if fit else self.location_models:
            rows = np.flatnonzero(types == action)
            if fit and self.outlier_filter and len(rows) >= OUTLIER_MIN_ACTIONS:
                self.location_filters[action] = fit_outlier_filter(positions[rows])
            if action in self.location_filters and len(rows):
                rows = rows[self.location_filters[action].predict(positions[rows]) == 1]
            yield action, rows

    def _parents(self, actions, positions, features, fit):
        families = actions["next_family"].to_numpy()
        for action, rows in self._spatial_rows(actions, positions, fit):
            group = self.groups.get(action, "location")
            memberships = self.location_models[action].predict_proba(positions[rows])
            for i, weights in enumerate(memberships.T):
                name = f"{action}_{i}"
                if action == "receival" and self.receival_split:
                    for family in NEXT_FAMILIES:
                        branch = families[rows] == family
                        if (weights[branch] > 0).any():
                            yield f"{name}__{family}", group, rows[branch], weights[branch]
                else:
                    yield name, group, *self._filter_dynamics(name, group, features, rows, weights, fit)

    # Mixture learning
    def _fit_mixtures(self, problems, stage):
        tasks = [(name, k) for name, problem in problems.items() for k in range(1, problem[3] + 1)]
        tasks.sort(key=lambda task: len(problems[task[0]][2]) * task[1], reverse=True)
        jobs = ((name, k, *problems[name][:3]) for name, k in tasks)
        with mp.get_context("spawn").Pool(self.workers, initialize_worker, (self.seed,)) as pool:
            fitted = tqdm(pool.imap_unordered(fit_mixture, jobs), total=len(tasks), desc=stage)
            candidates = [model for model in fitted if model is not None]
        candidates.sort(key=lambda model: (model.name, model.n_components))
        selected = {model.name: model for model in mixture.select_models_solo_bic(candidates)}
        return {name: selected[name] for name in problems if name in selected}


def initialize_worker(seed):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    mixture.RANDOM_STATE = seed
    threadpool_limits(limits=1)


def fit_mixture(job):
    name, n_components, density, points, weights = job
    model = mixture.MixtureModel(n_components, density).fit(points, weights)
    if model is not None:
        model.name = name
    return model


def unit_mixture(name):
    model = mixture.MixtureModel(1, mixture.UnitDensity).fit(np.empty((1, 0)))
    model.name = name
    model.feature_cols = []
    return model


def circular_linear(features, group):
    alpha = features[:, 0]
    return np.column_stack([np.sin(alpha), np.cos(alpha), features[:, 1 : len(FEATURES[group])]])


def fit_outlier_filter(points):
    neighbors = max(5, min(20, len(points) - 1))
    return LocalOutlierFactor(n_neighbors=neighbors, contamination="auto", novelty=True).fit(points)
