from __future__ import annotations

from dataclasses import dataclass, fields
from pathlib import Path
import re
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Arc, Circle, Ellipse, Rectangle
import numpy as np

try:
    import matplotsoccer as mps
except ImportError:
    mps = None


FIELD_XMAX = 105.0
FIELD_YMAX = 68.0
FIELD_ASPECT = FIELD_XMAX / FIELD_YMAX
LOC_ONLY_ACTIONS = frozenset({"receival"})
ARROW_GROUPS = frozenset({"angle", "angle_tempo", "angle_dist", "full"})
ActionSpec = Union[str, Tuple[str, str]]


@dataclass(frozen=True)
class MixPlusVisConfig:
    base_arrow: float = 10.0
    arrow_clip: Tuple[float, float] = (3.0, 28.0)
    vm_linewidth: float = 0.5
    vm_head_width: float = 2.5
    vm_head_length: float = 2.5
    tempo_width_range: Tuple[float, float] = (0.15, 1.25)
    tempo_quantiles: Tuple[float, float] = (0.10, 0.90)
    tempo_gamma: float = 2.0
    alpha_by_prior: bool = True
    alpha_min: float = 0.25
    show_single_stage2: bool = False
    use_lognormal_mean: bool = False
    ellipse_alpha_blue: float = 0.50
    ellipse_alpha_grey: float = 0.35
    multi_ellipse_color: str = "grey"
    fig5_ellipse_color_multi: str = "gainsboro"
    diff_gamma: float = 1.0
    cb_fraction: float = 0.065
    cb_pad: float = 0.02
    cb_orientation: str = "horizontal"
    font_family: str = "Times New Roman"

    def __post_init__(self) -> None:
        if not (0 < self.arrow_clip[0] <= self.arrow_clip[1]):
            raise ValueError("arrow_clip must satisfy 0 < low <= high")
        if not (0 <= self.tempo_width_range[0] < self.tempo_width_range[1]):
            raise ValueError("tempo_width_range must satisfy 0 <= low < high")
        if not (0 <= self.tempo_quantiles[0] < self.tempo_quantiles[1] <= 1):
            raise ValueError("tempo_quantiles must satisfy 0 <= low < high <= 1")
        if not (0 <= self.alpha_min <= 1):
            raise ValueError("alpha_min must be in [0, 1]")
        if not np.isfinite(self.diff_gamma) or self.diff_gamma <= 0:
            raise ValueError("diff_gamma must be a positive finite number")


DTDVisConfig = MixPlusVisConfig


def field(ax):
    if mps is not None:
        ax = mps.field(ax=ax, show=False)
    else:
        _fallback_field(ax)
    ax.set(xlim=(-1, FIELD_XMAX + 1), ylim=(-1, FIELD_YMAX + 1), aspect="equal")
    ax.axis("off")
    return ax


def _fallback_field(ax) -> None:
    line, lw = mpl.rcParams["axes.edgecolor"], 1.0
    ax.add_patch(Rectangle((0, 0), FIELD_XMAX, FIELD_YMAX, fill=False, ec=line, lw=lw))
    ax.plot([FIELD_XMAX / 2] * 2, [0, FIELD_YMAX], color=line, lw=lw)
    ax.add_patch(Circle((FIELD_XMAX / 2, FIELD_YMAX / 2), 9.15, fill=False, ec=line, lw=lw))
    ax.add_patch(Circle((FIELD_XMAX / 2, FIELD_YMAX / 2), 0.15, color=line))
    penalty_y, goal_y = (FIELD_YMAX - 40.32) / 2, (FIELD_YMAX - 18.32) / 2
    for left in (True, False):
        x_pen, x_goal = (0, 0) if left else (FIELD_XMAX - 16.5, FIELD_XMAX - 5.5)
        ax.add_patch(Rectangle((x_pen, penalty_y), 16.5, 40.32, fill=False, ec=line, lw=lw))
        ax.add_patch(Rectangle((x_goal, goal_y), 5.5, 18.32, fill=False, ec=line, lw=lw))
        spot_x = 11 if left else FIELD_XMAX - 11
        ax.add_patch(Circle((spot_x, FIELD_YMAX / 2), 0.15, color=line))
        theta1, theta2 = (-53, 53) if left else (127, 233)
        ax.add_patch(Arc((spot_x, FIELD_YMAX / 2), 18.3, 18.3, theta1=theta1, theta2=theta2, ec=line, lw=lw))


def add_ellipse(ax, mean, covariance, color=None, alpha: float = 0.7, min_size: float = 3.0):
    mean = np.asarray(mean, dtype=float).reshape(-1)
    covariance = np.asarray(covariance, dtype=float)
    if mean.size != 2 or covariance.shape != (2, 2):
        raise ValueError("mean must have shape (2,) and covariance shape (2, 2)")
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(covariance)):
        raise ValueError("ellipse parameters must be finite")

    values, vectors = np.linalg.eigh((covariance + covariance.T) * 0.5)
    order = np.argsort(values)[::-1]
    values, vectors = np.clip(values[order], 0, None), vectors[:, order]
    width, height = np.maximum(2 * np.sqrt(2 * values), min_size)
    angle = np.degrees(np.arctan2(vectors[1, 0], vectors[0, 0]))
    face = mpl.rcParams["patch.facecolor"] if color is None else color
    ax.add_patch(Ellipse(mean, width, height, angle=angle, fc=face, ec="none", alpha=alpha))
    return ax


def add_ellips(ax, mean, covar, color=None, alpha: float = 0.7):
    return add_ellipse(ax, mean, covar, color=color, alpha=alpha)


def _models(models: Any) -> dict[str, Any]:
    if models is None:
        return {}
    if isinstance(models, dict) and all(isinstance(key, str) for key in models):
        return models
    if isinstance(models, Mapping):
        return {str(key): value for key, value in models.items()}
    return {str(model.name): model for model in models}


def _group(model: Any) -> str:
    if getattr(model, "is_fallback", False) or "UnitDensity" in str(getattr(model, "distribution_name", "")):
        return "loc"
    group = str(getattr(model, "dtd_group", ""))
    if group in {"loc", "angle", "angle_tempo", "angle_dist", "full", "tempo"}:
        return group

    cols = tuple(str(col) for col in (getattr(model, "feature_cols", None) or ()))
    by_cols = {
        (): "loc",
        ("alpha",): "angle",
        ("alpha", "logt"): "angle_tempo",
        ("alpha", "logd"): "angle_dist",
        ("alpha", "logd", "logt"): "full",
        ("logt",): "tempo",
    }
    if cols in by_cols:
        return by_cols[cols]
    submodels = list(getattr(model, "submodels", ()))
    if not submodels:
        return "loc"
    sm = submodels[0]
    if hasattr(sm, "mean_y1") or (hasattr(sm, "B") and np.asarray(sm.B).ndim == 2):
        return "full"
    if hasattr(sm, "B"):
        raise ValueError(
            f"Cannot infer distance versus tempo for {getattr(model, 'name', '<unnamed>')}; "
            "preserve dtd_group or feature_cols on the fitted model."
        )
    return "angle" if hasattr(sm, "loc") else "loc"


def _representative(sm: Any, group: str, cfg: MixPlusVisConfig):
    if group not in ARROW_GROUPS:
        return None, None, None
    theta = float(np.asarray(sm.loc).reshape(-1)[0])
    design = np.array([1.0, np.cos(theta), np.sin(theta)])
    logd = logt = None
    vard = vart = 0.0

    if group == "full":
        if hasattr(sm, "B"):
            mu = np.asarray(design @ np.asarray(sm.B, dtype=float)).reshape(-1)
            if mu.size != 2:
                raise ValueError("full DTD component must produce [logd, logt]")
            logd, logt = map(float, mu)
        else:
            logd, logt = float(sm.mean_y1), float(sm.mean_y2)
        if hasattr(sm, "Sigma"):
            sigma = np.asarray(sm.Sigma, dtype=float)
            vard, vart = float(sigma[0, 0]), float(sigma[1, 1])
        else:
            vard, vart = float(getattr(sm, "std_y1", 0)) ** 2, float(getattr(sm, "std_y2", 0)) ** 2

    elif group in {"angle_dist", "angle_tempo"}:
        if hasattr(sm, "B"):
            mu, variance = float(design @ np.asarray(sm.B, dtype=float).reshape(-1)), float(getattr(sm, "std", 0)) ** 2
        else:
            mu, variance = float(sm.mean_y), float(getattr(sm, "std_y", 0)) ** 2
        if group == "angle_dist":
            logd, vard = mu, variance
        else:
            logt, vart = mu, variance

    mean_shift = 0.5 if cfg.use_lognormal_mean else 0.0
    distance = None if logd is None else float(np.exp(logd + mean_shift * max(vard, 0)))
    tempo = None if logt is None else float(np.exp(logt + mean_shift * max(vart, 0)))
    return theta, distance, tempo


def _scales(loc_model: Any, stage2: Mapping[str, Any], cfg: MixPlusVisConfig):
    distances, logtempos = [], []
    for index in range(len(loc_model.submodels)):
        model = stage2.get(f"{loc_model.name}_{index}")
        if model is None or _group(model) not in ARROW_GROUPS:
            continue
        for sm in model.submodels:
            _, distance, tempo = _representative(sm, _group(model), cfg)
            if distance is not None and np.isfinite(distance) and distance > 0:
                distances.append(distance)
            if tempo is not None and np.isfinite(tempo) and tempo > 0:
                logtempos.append(float(np.log(tempo)))

    distance_ref = float(np.median(distances)) if distances else 15.0
    if logtempos:
        low, high = map(float, np.quantile(logtempos, cfg.tempo_quantiles))
        if high <= low + 1e-6:
            center = float(np.median(logtempos))
            low, high = center - 0.5, center + 0.5
    else:
        low, high = float(np.log(0.5)), float(np.log(6.0))
    return distance_ref, low, high


def _draw_arrows_for_action(loc_model: Any, stage2: Mapping[str, Any], cfg: MixPlusVisConfig) -> bool:
    if str(loc_model.name).lower() in LOC_ONLY_ACTIONS:
        return False
    drawable = [
        stage2.get(f"{loc_model.name}_{index}")
        for index in range(len(loc_model.submodels))
    ]
    drawable = [model for model in drawable if model is not None and _group(model) in ARROW_GROUPS]
    return bool(drawable) and (cfg.show_single_stage2 or any(int(model.n_components) >= 2 for model in drawable))


def _draw_arrow(ax, x, y, sm, group, scales, cfg, color, alpha) -> None:
    theta, distance, tempo = _representative(sm, group, cfg)
    if theta is None:
        return
    distance_ref, tempo_low, tempo_high = scales
    length = cfg.base_arrow
    if distance is not None:
        length = np.clip(
            cfg.base_arrow * distance / max(distance_ref, 1e-12),
            *cfg.arrow_clip,
        )
    dx, dy = float(length * np.cos(theta)), float(length * np.sin(theta))

    if tempo is None:
        ax.arrow(
            x, y, dx, dy, head_width=cfg.vm_head_width, head_length=cfg.vm_head_length,
            linewidth=cfg.vm_linewidth, length_includes_head=True, fc=color, ec=color,
            alpha=alpha, zorder=3,
        )
        return

    scaled = np.clip((np.log(max(tempo, 1e-12)) - tempo_low) / max(tempo_high - tempo_low, 1e-12), 0, 1)
    fastness = float((1 - scaled) ** cfg.tempo_gamma)
    width_low, width_high = cfg.tempo_width_range
    width = float(width_low + (width_high - width_low) * fastness)
    relative = (width - width_low) / max(width_high - width_low, 1e-12)
    ax.arrow(
        x, y, dx, dy, width=width,
        head_width=(4 + 3 * relative) / 2.5,
        head_length=(4 + 3 * relative) / 3.5,
        linewidth=0, length_includes_head=True, fc=color, ec=color,
        alpha=alpha, zorder=3,
    )


def _draw_stage2(ax, x, y, model, scales, cfg, colors=None, force_alpha=None) -> None:
    group = _group(model)
    if group not in ARROW_GROUPS:
        return
    n = len(model.submodels)
    priors = np.asarray(getattr(model, "priors", np.ones(n)), dtype=float).reshape(-1)
    if priors.size != n or not np.all(np.isfinite(priors)):
        priors = np.ones(n)
    priors = np.maximum(priors, 0)
    prior_max = max(float(priors.max()), 1e-12)
    colors = ["black"] * n if colors is None else list(colors)
    if len(colors) != n:
        raise ValueError("colors length must equal the number of stage-2 components")

    alphas = []
    for index in range(n):
        if force_alpha is not None:
            alpha = float(force_alpha)
        elif cfg.alpha_by_prior:
            alpha = cfg.alpha_min + (1 - cfg.alpha_min) * float(priors[index]) / prior_max
        else:
            alpha = 1.0
        alphas.append(alpha)

    for index in sorted(range(n), key=lambda i: (alphas[i], i)):
        _draw_arrow(
            ax, x, y, model.submodels[index], group, scales, cfg,
            colors[index], alphas[index],
        )


def _vector(vector: Any, name: str) -> dict[str, float]:
    if getattr(vector, "ndim", None) == 2 and hasattr(vector, "iloc"):
        if len(vector) != 1:
            raise ValueError(f"{name} DataFrame must contain exactly one row")
        vector = vector.iloc[0]
    if not isinstance(vector, Mapping) and not hasattr(vector, "items"):
        raise TypeError(f"{name} must be a mapping, pandas Series, or one-row DataFrame")
    data: dict[str, float] = {}
    for raw_key, raw_value in vector.items():
        key, value = str(raw_key), float(raw_value)
        if key in data:
            raise ValueError(f"duplicate {name} key after string conversion: {key}")
        if not np.isfinite(value):
            raise ValueError(f"{name}[{key!r}] is not finite")
        data[key] = value
    return data


def _get(data: Mapping[str, float], key: str, name: str, strict: bool) -> float:
    if key in data:
        return float(data[key])
    if strict:
        raise KeyError(f"Missing {name} key: {key}")
    return 0.0


def _loc_weight(data: Mapping[str, float], action: str, index: int, name: str, strict: bool) -> float:
    exact = f"{action}_{index}_0"
    if exact in data:
        return float(data[exact])
    prefix = f"{action}_{index}__"
    branch_values = [value for key, value in data.items() if key.startswith(prefix) and key.endswith("_0")]
    if branch_values:
        return float(sum(branch_values))
    return _get(data, exact, name, strict)


def _style_values(loc_model, stage2, p1, p2, cfg, strict):
    use_arrows = _draw_arrows_for_action(loc_model, stage2, cfg)
    values = []
    for index in range(len(loc_model.submodels)):
        model = stage2.get(f"{loc_model.name}_{index}")
        if use_arrows and model is not None and _group(model) in ARROW_GROUPS:
            for component in range(int(model.n_components)):
                key = f"{model.name}_{component}"
                values.append(_get(p1, key, "vec_p1", strict) - _get(p2, key, "vec_p2", strict))
        else:
            values.append(
                _loc_weight(p1, str(loc_model.name), index, "vec_p1", strict)
                - _loc_weight(p2, str(loc_model.name), index, "vec_p2", strict)
            )
    return values


def _specs(items: Optional[Union[str, Sequence[ActionSpec]]], available: Sequence[str]):
    raw = list(available) if items is None else ([items] if isinstance(items, str) else list(items))
    if not raw:
        raise ValueError("at least one panel is required")
    return [
        (str(item[0]), str(item[1])) if isinstance(item, (tuple, list)) and len(item) == 2 else (str(item), str(item))
        for item in raw
    ]


def _branch_specs(data: Mapping[str, float], action: str, branches: Optional[Sequence[ActionSpec]]):
    if branches is None:
        pattern = re.compile(rf"^{re.escape(action)}_\d+__(.+)_0$")
        found = sorted({match.group(1) for key in data for match in [pattern.match(key)] if match})
        if not found:
            raise KeyError(f"No next-action branch columns found for {action!r}")
        branches = found
    result = []
    for item in branches:
        if isinstance(item, (tuple, list)) and len(item) == 2:
            branch, title = str(item[0]), str(item[1])
        else:
            branch, title = str(item), ""
        branch = branch if branch.startswith("next_") else f"next_{branch}"
        result.append((branch, title or branch.removeprefix("next_").replace("_", " ").title()))
    if not result:
        raise ValueError("branches must not be empty")
    return result


def _norm(values, gamma: float = 1.0) -> mpl.colors.Normalize:
    bound = max(
        (abs(float(value)) for value in np.asarray(values).ravel() if np.isfinite(value)),
        default=0,
    ) or 1e-6
    forward = lambda x: np.sign(x) * np.abs(x) ** gamma
    inverse = lambda x: np.sign(x) * np.abs(x) ** (1.0 / gamma)
    return mpl.colors.FuncNorm((forward, inverse), vmin=-bound, vmax=bound)


def _grid(n: int, ncols: Optional[int], nrows: Optional[int], panel_height: float):
    if ncols is None and nrows is None:
        ncols = int(np.ceil(np.sqrt(n)))
    if ncols is None:
        if not nrows or nrows < 1:
            raise ValueError("nrows must be positive")
        ncols = int(np.ceil(n / nrows))
    if nrows is None:
        if ncols < 1:
            raise ValueError("ncols must be positive")
        nrows = int(np.ceil(n / ncols))
    if nrows * ncols < n:
        raise ValueError("grid is too small for the requested panels")
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(panel_height * FIELD_ASPECT * ncols, panel_height * nrows),
        squeeze=False,
    )
    flat = axes.ravel()
    for ax in flat[n:]:
        ax.axis("off")
    return fig, flat


def _tag(index: int) -> str:
    index += 1
    chars = []
    while index:
        index, remainder = divmod(index - 1, 26)
        chars.append(chr(97 + remainder))
    return "".join(reversed(chars))


def _set_panel_title(ax, index: int, title: str, panel_labels: bool) -> None:
    label = f"({_tag(index)}) {title}" if panel_labels else title
    ax.set_title(label, fontsize=18, y=-0.05, pad=-10)


def _colorbar_pad(cfg: MixPlusVisConfig) -> float:
    return max(cfg.cb_pad, 0.10) if cfg.cb_orientation == "horizontal" else cfg.cb_pad


def _format_colorbar(colorbar):
    colorbar.set_ticks(np.linspace(colorbar.norm.vmin, colorbar.norm.vmax, 5))
    colorbar.formatter = mpl.ticker.ScalarFormatter(useMathText=True)
    colorbar.update_ticks()
    colorbar.ax.tick_params(labelsize=10)
    return colorbar


def _shared_colorbar(fig, axes, cmap, norm, cfg: MixPlusVisConfig):
    mappable = mpl.cm.ScalarMappable(cmap=cmap, norm=norm)
    if cfg.cb_orientation == "horizontal":
        cax = fig.add_axes([0.20, 0.035, 0.60, 0.020])
        colorbar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
    else:
        cax = fig.add_axes([0.92, 0.18, 0.018, 0.64])
        colorbar = fig.colorbar(mappable, cax=cax, orientation="vertical")
    return _format_colorbar(colorbar)


def _finish(fig, save_path, dpi: int, show: bool) -> None:
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    if show:
        plt.show()


def draw_prototype_panel(
    ax,
    loc_model: Any,
    stage2_models: Any,
    cfg: Optional[MixPlusVisConfig] = None,
    *,
    draw_field: bool = True,
    verbose: bool = False,
):
    cfg, stage2 = cfg or MixPlusVisConfig(), _models(stage2_models)
    if draw_field:
        field(ax)
    use_arrows = _draw_arrows_for_action(loc_model, stage2, cfg)
    scales = _scales(loc_model, stage2, cfg)

    for index, gaussian in enumerate(loc_model.submodels):
        add_ellipse(
            ax, gaussian.mean, gaussian.cov,
            color=cfg.multi_ellipse_color if use_arrows else None,
            alpha=cfg.ellipse_alpha_grey if use_arrows else cfg.ellipse_alpha_blue,
        )
        model = stage2.get(f"{loc_model.name}_{index}")
        if use_arrows and model is not None and _group(model) in ARROW_GROUPS:
            x, y = np.asarray(gaussian.mean, dtype=float).reshape(2)
            _draw_stage2(ax, float(x), float(y), model, scales, cfg)

    if verbose:
        groups = {}
        for index in range(len(loc_model.submodels)):
            model = stage2.get(f"{loc_model.name}_{index}")
            group = "missing" if model is None else _group(model)
            groups[group] = groups.get(group, 0) + 1
        details = [
            f"locations={len(loc_model.submodels)}",
            f"stage2={groups}",
            f"arrows={'on' if use_arrows else 'off'}",
        ]
        if any(group in {"angle_dist", "full"} for group in groups):
            details.append(f"distance_ref={scales[0]:.3f}")
        if any(group in {"angle_tempo", "full"} for group in groups):
            details.append(f"tempo_log_range=({scales[1]:.3f}, {scales[2]:.3f})")
        print(f"[MixPlusVis] {loc_model.name}: " + ", ".join(details))
    return ax


def draw_style_difference_panel(
    ax,
    loc_model: Any,
    stage2_models: Any,
    vec_p1: Any,
    vec_p2: Any,
    cfg: Optional[MixPlusVisConfig] = None,
    *,
    cmap: Any = None,
    norm: Optional[mpl.colors.Normalize] = None,
    show_colorbar: bool = True,
    strict: bool = True,
    draw_field: bool = True,
    verbose: bool = False,
):
    cfg, stage2 = cfg or MixPlusVisConfig(), _models(stage2_models)
    p1, p2 = _vector(vec_p1, "vec_p1"), _vector(vec_p2, "vec_p2")
    values = _style_values(loc_model, stage2, p1, p2, cfg, strict)
    cmap = mpl.colormaps.get_cmap(cmap or "bwr_r")
    norm = norm if norm is not None else _norm(values, cfg.diff_gamma)
    if draw_field:
        field(ax)

    use_arrows = _draw_arrows_for_action(loc_model, stage2, cfg)
    scales = _scales(loc_model, stage2, cfg)
    signals = []
    sequence = 0

    for index, gaussian in enumerate(loc_model.submodels):
        model = stage2.get(f"{loc_model.name}_{index}")
        if use_arrows and model is not None and _group(model) in ARROW_GROUPS:
            add_ellipse(ax, gaussian.mean, gaussian.cov, cfg.fig5_ellipse_color_multi, 1.0)
            x, y = np.asarray(gaussian.mean, dtype=float).reshape(2)
            group = _group(model)
            for component, sm in enumerate(model.submodels):
                value = (
                    _get(p1, f"{model.name}_{component}", "vec_p1", strict)
                    - _get(p2, f"{model.name}_{component}", "vec_p2", strict)
                )
                signals.append(
                    (abs(value), sequence, "arrow", (float(x), float(y), sm, group, value))
                )
                sequence += 1
        else:
            value = (
                _loc_weight(p1, str(loc_model.name), index, "vec_p1", strict)
                - _loc_weight(p2, str(loc_model.name), index, "vec_p2", strict)
            )
            signals.append((abs(value), sequence, "ellipse", (gaussian, value)))
            sequence += 1

    for _, _, kind, payload in sorted(signals, key=lambda item: (item[0], item[1])):
        if kind == "arrow":
            x, y, sm, group, value = payload
            _draw_arrow(ax, x, y, sm, group, scales, cfg, cmap(norm(value)), 1.0)
        else:
            gaussian, value = payload
            add_ellipse(ax, gaussian.mean, gaussian.cov, cmap(norm(value)), 1.0)

    if show_colorbar:
        colorbar = ax.figure.colorbar(
            mpl.cm.ScalarMappable(cmap=cmap, norm=norm), ax=ax,
            fraction=cfg.cb_fraction, pad=_colorbar_pad(cfg),
            orientation=cfg.cb_orientation,
        )
        _format_colorbar(colorbar)
    if verbose:
        print(
            f"[MixPlusVis] {loc_model.name}: "
            f"difference_range=({min(values):.6f}, {max(values):.6f}), "
            f"diff_gamma={cfg.diff_gamma:g}"
        )
    return ax


def show_prototypical_actions(
    loc_models: Any,
    stage2_models: Any,
    actions: Optional[Union[str, Sequence[ActionSpec]]] = None,
    *,
    ncols: Optional[int] = None,
    nrows: Optional[int] = None,
    panel_height: float = 4.5,
    cfg: Optional[MixPlusVisConfig] = None,
    panel_labels: bool = True,
    save_path: Optional[Union[str, Path]] = None,
    dpi: int = 600,
    show: bool = True,
    verbose: bool = False,
):
    cfg, loc = cfg or MixPlusVisConfig(), _models(loc_models)
    stage2 = _models(stage2_models)
    specs = _specs(actions, list(loc))
    missing = [action for action, _ in specs if action not in loc]
    if missing:
        raise KeyError(f"Missing location models: {missing}")

    if verbose:
        print(
            "[MixPlusVis] encoding: ellipse=location, angle=direction, "
            "length=distance, width=fastness, opacity=stage-2 prior"
        )
    with mpl.rc_context({"font.family": cfg.font_family}):
        fig, axes = _grid(len(specs), ncols, nrows, panel_height)
        for index, (action, title) in enumerate(specs):
            draw_prototype_panel(axes[index], loc[action], stage2, cfg, verbose=verbose)
            _set_panel_title(axes[index], index, title, panel_labels)
        fig.subplots_adjust(wspace=-0.18, hspace=0.18)
        _finish(fig, save_path, dpi, show)
    return fig, axes[: len(specs)]


show_prototypes = show_prototypical_actions


def show_style_differences(
    loc_models: Any,
    stage2_models: Any,
    vec_p1: Any,
    vec_p2: Any,
    actions: Optional[Union[str, Sequence[ActionSpec]]] = None,
    *,
    ncols: Optional[int] = None,
    nrows: Optional[int] = None,
    panel_height: float = 4.5,
    cfg: Optional[MixPlusVisConfig] = None,
    panel_labels: bool = True,
    cmap: Any = None,
    colorbar: Union[bool, str] = "each",
    strict: bool = True,
    save_path: Optional[Union[str, Path]] = None,
    dpi: int = 600,
    show: bool = True,
    verbose: bool = False,
):
    colorbar = "each" if colorbar is True else colorbar
    if colorbar not in {"each", "shared", False}:
        raise ValueError("colorbar must be 'each', 'shared', or False")

    cfg, loc, stage2 = cfg or MixPlusVisConfig(), _models(loc_models), _models(stage2_models)
    p1, p2 = _vector(vec_p1, "vec_p1"), _vector(vec_p2, "vec_p2")
    specs = _specs(actions, list(loc))
    missing = [action for action, _ in specs if action not in loc]
    if missing:
        raise KeyError(f"Missing location models: {missing}")
    cmap = mpl.colormaps.get_cmap(cmap or "bwr_r")
    shared_norm = None
    if colorbar == "shared":
        shared_norm = _norm(
            [
                value
                for action, _ in specs
                for value in _style_values(loc[action], stage2, p1, p2, cfg, strict)
            ],
            cfg.diff_gamma,
        )
    if verbose:
        print(
            "[MixPlusVis] style difference: geometry=prototype, "
            f"color=vec_p1-vec_p2, scale={'shared' if colorbar == 'shared' else 'per-action'}, "
            f"diff_gamma={cfg.diff_gamma:g}"
        )

    with mpl.rc_context({"font.family": cfg.font_family}):
        fig, axes = _grid(len(specs), ncols, nrows, panel_height)
        for index, (action, title) in enumerate(specs):
            values = _style_values(loc[action], stage2, p1, p2, cfg, strict)
            draw_style_difference_panel(
                axes[index], loc[action], stage2, p1, p2, cfg,
                cmap=cmap,
                norm=shared_norm if shared_norm is not None else _norm(values, cfg.diff_gamma),
                show_colorbar=colorbar == "each", strict=strict, verbose=verbose,
            )
            _set_panel_title(axes[index], index, title, panel_labels)
        if colorbar == "shared":
            if cfg.cb_orientation == "horizontal":
                fig.subplots_adjust(wspace=0.04, hspace=0.24, bottom=0.15)
            else:
                fig.subplots_adjust(wspace=0.04, hspace=0.24, right=0.90)
            _shared_colorbar(fig, axes[: len(specs)], cmap, shared_norm, cfg)
        else:
            hspace = 0.18 if colorbar is False else (0.40 if cfg.cb_orientation == "horizontal" else 0.24)
            fig.subplots_adjust(wspace=-0.18, hspace=hspace)
        _finish(fig, save_path, dpi, show)
    return fig, axes[: len(specs)]


def show_receive_branches(
    loc_models: Any,
    vector: Any,
    branches: Optional[Sequence[ActionSpec]] = None,
    *,
    action: str = "receival",
    reference: Any = None,
    ncols: Optional[int] = None,
    nrows: Optional[int] = None,
    panel_height: float = 4.5,
    cfg: Optional[MixPlusVisConfig] = None,
    panel_labels: bool = True,
    cmap: Any = None,
    colorbar: bool = True,
    save_path: Optional[Union[str, Path]] = None,
    dpi: int = 600,
    show: bool = True,
    verbose: bool = False,
):
    if action not in LOC_ONLY_ACTIONS:
        raise ValueError(f"This function is reserved for loc-only actions: {sorted(LOC_ONLY_ACTIONS)}")
    cfg, loc = cfg or MixPlusVisConfig(), _models(loc_models)
    if action not in loc:
        raise KeyError(f"Missing location model: {action}")
    data = _vector(vector, "vector")
    ref = None if reference is None else _vector(reference, "reference")
    specs = _branch_specs(data if ref is None else {**ref, **data}, action, branches)
    loc_model = loc[action]
    matrix = np.zeros((len(specs), len(loc_model.submodels)))

    for row, (branch, _) in enumerate(specs):
        present = False
        for index in range(len(loc_model.submodels)):
            key = f"{action}_{index}__{branch}_0"
            present |= key in data or (ref is not None and key in ref)
            matrix[row, index] = data.get(key, 0.0) - (0.0 if ref is None else ref.get(key, 0.0))
        if not present:
            raise KeyError(f"No columns found for branch {branch!r}")

    if ref is None:
        if np.any(matrix < -1e-12):
            raise ValueError("Receive branch weights must be non-negative; pass reference=... for differences")
        matrix = np.maximum(matrix, 0)
        norm = mpl.colors.Normalize(0, max(float(matrix.max()), 1e-12))
        cmap = mpl.colormaps.get_cmap(cmap or "Blues")
        mode = "joint weight"
    else:
        norm, cmap, mode = (
            _norm(matrix, cfg.diff_gamma),
            mpl.colormaps.get_cmap(cmap or "bwr_r"),
            "difference",
        )

    with mpl.rc_context({"font.family": cfg.font_family}):
        fig, axes = _grid(len(specs), ncols, nrows, panel_height)
        for row, (_, title) in enumerate(specs):
            field(axes[row])
            order = np.argsort(np.abs(matrix[row]), kind="stable")
            for index in order:
                gaussian = loc_model.submodels[int(index)]
                add_ellipse(
                    axes[row], gaussian.mean, gaussian.cov,
                    cmap(norm(matrix[row, index])), 1.0,
                )
            _set_panel_title(axes[row], row, title, panel_labels)
        if colorbar:
            if cfg.cb_orientation == "horizontal":
                fig.subplots_adjust(wspace=0.04, hspace=0.24, bottom=0.15)
            else:
                fig.subplots_adjust(wspace=0.04, hspace=0.24, right=0.90)
            _shared_colorbar(fig, axes[: len(specs)], cmap, norm, cfg)
        else:
            fig.subplots_adjust(wspace=0.037, hspace=0.18)
        _finish(fig, save_path, dpi, show)

    if verbose:
        print(f"[MixPlusVis] {action} branches ({mode}):")
        for row, (branch, _) in enumerate(specs):
            print(
                f"  {branch}: total={matrix[row].sum():.6f}, "
                f"range=({matrix[row].min():.6f}, {matrix[row].max():.6f})"
            )
    return fig, axes[: len(specs)]


def show_all_models_dtd_like(loc_models: Any, stage2_models: Any, figsize: float = 8.0, **kwargs):
    kwargs.pop("show_notation", None)
    names = {item.name for item in fields(MixPlusVisConfig)}
    cfg = MixPlusVisConfig(**{key: kwargs.pop(key) for key in list(kwargs) if key in names})
    show, verbose = bool(kwargs.pop("show", True)), bool(kwargs.pop("verbose", True))
    if kwargs:
        raise TypeError(f"Unexpected arguments: {sorted(kwargs)}")
    return [
        show_prototypical_actions(
            [model], stage2_models, str(model.name), panel_height=max(figsize / FIELD_ASPECT, 2.5),
            cfg=cfg, panel_labels=False, show=show, verbose=verbose,
        )
        for model in _models(loc_models).values()
    ]


__all__ = [
    "MixPlusVisConfig", "DTDVisConfig", "field", "add_ellipse", "add_ellips",
    "draw_prototype_panel", "draw_style_difference_panel", "show_prototypical_actions",
    "show_prototypes", "show_style_differences", "show_receive_branches",
    "show_all_models_dtd_like",
]
