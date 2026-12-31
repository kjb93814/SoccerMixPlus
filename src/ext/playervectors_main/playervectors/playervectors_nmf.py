from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from sklearn.decomposition import NMF


MissingMinutesPolicy = Literal["raise", "warn_zero"]


@dataclass(frozen=True)
class SpadlColumns:
    player_id: str = "player_id"
    action_type: str = "type_name"
    start_x: str = "start_x"
    start_y: str = "start_y"
    end_x: str = "end_x"
    end_y: str = "end_y"


class PlayerVectorsNMF:
    def __init__(
        self,
        grid: Tuple[int, int] = (50, 50),
        sigma: float = 3.0,
        actions: Sequence[str] = ("shot", "cross", "dribble", "pass"),
        components: Sequence[int] = (4, 4, 5, 5),
        use_end_location_actions: Optional[Set[str]] = None,
        x_range: Tuple[float, float] = (0.0, 105.0),
        y_range: Tuple[float, float] = (0.0, 68.0),
        nmf_init: str = "nndsvd",
        nmf_max_iter: int = 1000,
        nmf_random_state: int = 42,
    ) -> None:
        if len(actions) != len(components):
            raise ValueError("len(actions) must equal len(components).")

        self.grid = tuple(int(v) for v in grid)
        self.sigma = float(sigma)

        self.actions = list(actions)
        self.components_per_action = list(int(k) for k in components)

        self.use_end_location_actions = set(use_end_location_actions or {"pass"})
        self.x_range = (float(x_range[0]), float(x_range[1]))
        self.y_range = (float(y_range[0]), float(y_range[1]))

        self.nmf_init = str(nmf_init)
        self.nmf_max_iter = int(nmf_max_iter)
        self.nmf_random_state = int(nmf_random_state)

        self.nmf_models_: Dict[str, NMF] = {}
        self.player_ids_: List[int] = []
        self.player_vectors_: Dict[int, np.ndarray] = {}
        self.player_names_: Dict[int, str] = {}

        self._action_feature_dim_: Dict[str, int] = {}

    def fit(
        self,
        df_events: pd.DataFrame,
        minutes_played: Dict[str, float],
        player_names: Optional[Dict[int, str]] = None,
        columns: SpadlColumns = SpadlColumns(),
        min_minutes: float = 0.0,
        missing_minutes_policy: MissingMinutesPolicy = "raise",
        verbose: bool = False,
    ) -> "PlayerVectorsNMF":
        self.player_names_ = dict(player_names or {})

        self.player_ids_ = self._select_player_ids(minutes_played, min_minutes=min_minutes)
        if len(self.player_ids_) == 0:
            raise ValueError("No eligible players after applying min_minutes filter.")

        X_by_action = self._build_action_matrices(
            df_events=df_events,
            player_ids=self.player_ids_,
            minutes_played=minutes_played,
            columns=columns,
            missing_minutes_policy=missing_minutes_policy,
        )

        W_by_action: Dict[str, np.ndarray] = {}
        self.nmf_models_.clear()
        self._action_feature_dim_.clear()

        for action, X in X_by_action.items():
            k = self._components_for_action(action)
            self._action_feature_dim_[action] = int(X.shape[1])

            if verbose:
                print(f"[fit] action={action} X.shape={X.shape} k={k}")

            n_samples, n_features = X.shape
            if k > min(n_samples, n_features):
                raise ValueError(
                    f"Cannot fit NMF for action '{action}': n_components={k} > min(n_samples, n_features)={min(n_samples, n_features)}. "
                    "This usually means you have too few training players after filtering (e.g., min_minutes too high)."
                )

            model = NMF(
                n_components=k,
                init=self.nmf_init,
                random_state=self.nmf_random_state,
                max_iter=self.nmf_max_iter,
            )
            W = model.fit_transform(X)
            self.nmf_models_[action] = model
            W_by_action[action] = W

        self.player_vectors_ = self._assemble_player_vectors(self.player_ids_, W_by_action)

        return self

    def transform(
        self,
        df_events: pd.DataFrame,
        minutes_played: Dict[str, float],
        player_names: Optional[Dict[int, str]] = None,
        columns: SpadlColumns = SpadlColumns(),
        min_minutes: float = 0.0,
        missing_minutes_policy: MissingMinutesPolicy = "raise",
        verbose: bool = False,
    ) -> Dict[int, np.ndarray]:
        self._require_fitted()

        player_ids = self._select_player_ids(minutes_played, min_minutes=min_minutes)
        if len(player_ids) == 0:
            return {}

        X_by_action = self._build_action_matrices(
            df_events=df_events,
            player_ids=player_ids,
            minutes_played=minutes_played,
            columns=columns,
            missing_minutes_policy=missing_minutes_policy,
        )

        W_by_action: Dict[str, np.ndarray] = {}
        for action in self.actions:
            if action not in self.nmf_models_:
                raise RuntimeError(f"Missing fitted NMF model for action '{action}'. Did you call fit()?")

            X = X_by_action[action]
            model = self.nmf_models_[action]

            expected = model.components_.shape[1]
            if X.shape[1] != expected:
                raise ValueError(
                    f"Feature dimension mismatch for action '{action}': "
                    f"X has {X.shape[1]} features, but model expects {expected}."
                )

            if verbose:
                print(f"[transform] action={action} X.shape={X.shape}")

            W_by_action[action] = model.transform(X)

        if player_names:
            self.player_names_.update(player_names)

        return self._assemble_player_vectors(player_ids, W_by_action)

    def fit_transform(
        self,
        df_events: pd.DataFrame,
        minutes_played: Dict[str, float],
        player_names: Optional[Dict[int, str]] = None,
        columns: SpadlColumns = SpadlColumns(),
        min_minutes: float = 0.0,
        missing_minutes_policy: MissingMinutesPolicy = "raise",
        verbose: bool = False,
    ) -> Dict[int, np.ndarray]:
        self.fit(
            df_events=df_events,
            minutes_played=minutes_played,
            player_names=player_names,
            columns=columns,
            min_minutes=min_minutes,
            missing_minutes_policy=missing_minutes_policy,
            verbose=verbose,
        )
        return dict(self.player_vectors_)

    def to_dataframe(self, player_vectors: Optional[Dict[int, np.ndarray]] = None) -> pd.DataFrame:
        if player_vectors is None:
            self._require_fitted()
            player_vectors = self.player_vectors_

        if not player_vectors:
            return pd.DataFrame()

        pids = sorted(player_vectors.keys())
        mat = np.stack([player_vectors[pid] for pid in pids], axis=0)
        cols = [f"c{i}" for i in range(1, mat.shape[1] + 1)]

        df = pd.DataFrame(mat, index=pids, columns=cols)
        if self.player_names_:
            df.insert(0, "player_name", [self.player_names_.get(pid, "") for pid in pids])
        return df

    def get_action_components(self, action: str) -> np.ndarray:
        self._require_fitted()
        if action not in self.nmf_models_:
            raise KeyError(f"Unknown or unfitted action '{action}'.")

        model = self.nmf_models_[action]
        comps = model.components_.astype(np.float32, copy=False)
        n_y, n_x = self.grid
        n_cells = n_y * n_x

        if action in self.use_end_location_actions:
            if comps.shape[1] != 2 * n_cells:
                raise ValueError(
                    f"Action '{action}' is configured to use end locations, but feature_dim={comps.shape[1]} "
                    f"does not match 2*n_cells={2*n_cells}."
                )
            start = comps[:, :n_cells].reshape(comps.shape[0], n_y, n_x)
            end = comps[:, n_cells:].reshape(comps.shape[0], n_y, n_x)
            return np.stack([start, end], axis=1)

        if comps.shape[1] != n_cells:
            raise ValueError(
                f"Action '{action}' uses start locations only, but feature_dim={comps.shape[1]} does not match n_cells={n_cells}."
            )
        return comps.reshape(comps.shape[0], n_y, n_x)


    def _require_fitted(self) -> None:
        if not self.nmf_models_:
            raise RuntimeError("This PlayerVectorsNMF instance is not fitted. Call `fit()` first.")

    def _select_player_ids(self, minutes_played: Dict[str, float], min_minutes: float) -> List[int]:
        pids = [pid for pid, mins in minutes_played.items() if float(mins) >= float(min_minutes)]
        pids.sort()
        return pids

    def _components_for_action(self, action: str) -> int:
        try:
            idx = self.actions.index(action)
        except ValueError as e:
            raise KeyError(f"Unknown action '{action}'. actions={self.actions}") from e
        return int(self.components_per_action[idx])

    def _validate_columns(self, df: pd.DataFrame, columns: SpadlColumns) -> None:
        required = [columns.player_id, columns.action_type, columns.start_x, columns.start_y]
        if any(a in self.use_end_location_actions for a in self.actions):
            required += [columns.end_x, columns.end_y]

        missing = [c for c in required if c not in df.columns]
        if missing:
            raise ValueError(f"df_events is missing required columns: {missing}")

    def _build_action_matrices(
        self,
        df_events: pd.DataFrame,
        player_ids: List[int],
        minutes_played: Dict[str, float],
        columns: SpadlColumns,
        missing_minutes_policy: MissingMinutesPolicy,
    ) -> Dict[str, np.ndarray]:
        self._validate_columns(df_events, columns)

        n_players = len(player_ids)
        n_y, n_x = self.grid
        n_cells = n_y * n_x

        minutes = np.array([float(minutes_played.get(pid, np.nan)) for pid in player_ids], dtype=np.float32)
        scale = self._minutes_to_scale(minutes, policy=missing_minutes_policy, player_ids=player_ids)

        player_index = pd.Index(player_ids)

        X_by_action: Dict[str, np.ndarray] = {}
        for action in self.actions:
            df_a = df_events.loc[df_events[columns.action_type] == action]

            start = self._count_norm_smooth_vectorized(
                df=df_a,
                player_index=player_index,
                scale=scale,
                x=df_a[columns.start_x].to_numpy(dtype=np.float32, copy=False) if len(df_a) else np.array([], dtype=np.float32),
                y=df_a[columns.start_y].to_numpy(dtype=np.float32, copy=False) if len(df_a) else np.array([], dtype=np.float32),
                player=df_a[columns.player_id].to_numpy(dtype=str, copy=False) if len(df_a) else np.array([], dtype=str),
            )

            if action in self.use_end_location_actions:
                end = self._count_norm_smooth_vectorized(
                    df=df_a,
                    player_index=player_index,
                    scale=scale,
                    x=df_a[columns.end_x].to_numpy(dtype=np.float32, copy=False) if len(df_a) else np.array([], dtype=np.float32),
                    y=df_a[columns.end_y].to_numpy(dtype=np.float32, copy=False) if len(df_a) else np.array([], dtype=np.float32),
                    player=df_a[columns.player_id].to_numpy(dtype=str, copy=False) if len(df_a) else np.array([], dtype=str),
                )

                X = np.concatenate([start, end], axis=1)
            else:
                X = start

            X_by_action[action] = X

        return X_by_action

    def _minutes_to_scale(
        self,
        minutes: np.ndarray,
        policy: MissingMinutesPolicy,
        player_ids: List[int],
    ) -> np.ndarray:
        bad = ~np.isfinite(minutes) | (minutes <= 0.0)
        if bad.any():
            bad_ids = [player_ids[i] for i in np.where(bad)[0][:10]]
            if policy == "raise":
                raise ValueError(
                    "Missing or non-positive minutes_played for some eligible players. "
                    f"Example player_ids={bad_ids}."
                )
            minutes = minutes.copy()
            minutes[bad] = np.inf

        scale = (90.0 / minutes).astype(np.float32)
        scale[~np.isfinite(scale)] = 0.0
        return scale

    def _count_norm_smooth_vectorized(
        self,
        df: pd.DataFrame,
        player_index: pd.Index,
        scale: np.ndarray,
        x: np.ndarray,
        y: np.ndarray,
        player: np.ndarray,
    ) -> np.ndarray:
        n_players = len(player_index)
        n_y, n_x = self.grid
        n_cells = n_y * n_x

        if x.size == 0:
            return np.zeros((n_players, n_cells), dtype=np.float32)

        row_idx = player_index.get_indexer(player)
        keep = row_idx >= 0

        x_bin = self._bin_1d(x, vmin=self.x_range[0], vmax=self.x_range[1], n_bins=n_x)
        y_bin = self._bin_1d(y, vmin=self.y_range[0], vmax=self.y_range[1], n_bins=n_y)

        keep &= (x_bin >= 0) & (y_bin >= 0)

        if not keep.any():
            return np.zeros((n_players, n_cells), dtype=np.float32)

        row_idx = row_idx[keep].astype(np.int64, copy=False)
        cell_idx = (y_bin[keep].astype(np.int64, copy=False) * n_x) + x_bin[keep].astype(np.int64, copy=False)

        linear = row_idx * n_cells + cell_idx
        counts = np.bincount(linear, minlength=n_players * n_cells).reshape(n_players, n_cells).astype(np.float32)

        counts_3d = counts.reshape(n_players, n_y, n_x)
        counts_3d *= scale.reshape(n_players, 1, 1)

        if self.sigma > 0:
            counts_3d = gaussian_filter(counts_3d, sigma=(0.0, self.sigma, self.sigma))

        counts_3d = np.clip(counts_3d, 0.0, None)

        return counts_3d.reshape(n_players, n_cells).astype(np.float32)

    @staticmethod
    def _bin_1d(values: np.ndarray, vmin: float, vmax: float, n_bins: int) -> np.ndarray:
        values = values.astype(np.float32, copy=False)
        idx = np.full(values.shape, -1, dtype=np.int64)

        finite = np.isfinite(values)
        if not finite.any():
            return idx

        in_range = finite & (values >= vmin) & (values <= vmax)
        if not in_range.any():
            return idx

        scale = n_bins / (vmax - vmin)
        raw = np.floor((values[in_range] - vmin) * scale).astype(np.int64)

        raw = np.clip(raw, 0, n_bins - 1)
        idx[in_range] = raw
        return idx

    def _assemble_player_vectors(
        self,
        player_ids: List[int],
        W_by_action: Dict[str, np.ndarray],
    ) -> Dict[int, np.ndarray]:
        total_dim = int(sum(self.components_per_action))
        out: Dict[int, np.ndarray] = {}

        n_players = len(player_ids)
        V = np.zeros((n_players, total_dim), dtype=np.float32)

        offset = 0
        for action, k in zip(self.actions, self.components_per_action):
            W = W_by_action[action]
            if W.shape != (n_players, k):
                raise ValueError(f"Unexpected W shape for action '{action}': {W.shape} expected {(n_players, k)}")
            V[:, offset : offset + k] = W
            offset += k

        for i, pid in enumerate(player_ids):
            out[pid] = V[i].copy()
        return out
