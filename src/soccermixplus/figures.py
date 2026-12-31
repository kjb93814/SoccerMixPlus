import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotsoccer
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import StrMethodFormatter

from src.ext.soccermix.vis_dtd import MixPlusVisConfig, show_prototypes, show_receive_branches, show_style_differences

from .config import load_config
from .data import find_id, load_season
from .models import load_model
from .roles import reconstruct_roles
from .style import StyleVectors, l1_normalize

FONTS = {"font.family": "Times New Roman", "mathtext.fontset": "cm"}
SEASON_COLORS = ("#2a44ec", "#DC143C")
MARKERS = {"pass": "o", "receival": "p", "shot": "h", "goal": "s"}
ABOVE_PITCH = 9000
DPI = 600


def symbol(action):
    return rf"$A_{{\mathrm{{{action}}}}}$".replace("_", "\u2010").replace("A\u2010", "A_")


# Data
def action_types(seasons, labels, path):
    counts = {label: season.actions["type_name"].value_counts() for label, season in zip(labels, seasons)}
    counts = pd.DataFrame(counts).fillna(0).sort_values(labels[0])
    rows, height = np.arange(len(counts)), 0.4

    fig, ax = plt.subplots(figsize=(8, 10))
    for label, color, offset in zip(labels, SEASON_COLORS, (height / 2, -height / 2)):
        bars = ax.barh(rows + offset, counts[label], height=height, color=color, label=label)
        ax.bar_label(bars, fmt="{:,.0f}", padding=4, fontsize=10)
    ax.set_title("Distribution of Action Types", fontsize=16, pad=20)
    ax.set_xlabel("Freq.", fontsize=14, labelpad=20)
    ax.set_ylabel("Action Type", fontsize=14, labelpad=20)
    ax.set_yticks(rows, map(symbol, counts.index), fontsize=14)
    ax.set_ylim(-0.5, len(counts) - 0.5)
    ax.set_xlim(0, 1.065 * counts.to_numpy().max())
    ax.tick_params(axis="x", labelsize=10)
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.grid(axis="x", linestyle="--", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=12, frameon=True)
    save(fig, path)


def goal_sequence(season, player, game_day, length, path):
    actions = season.actions
    matches = season.games.loc[season.games["game_day"] == game_day, "game_id"]
    scored = (actions["type_name"] == "goal") & (actions["player_id"] == find_id(season.player_names, player))
    goal = actions.index[scored & actions["game_id"].isin(matches)][0]
    sequence = actions.loc[goal - length + 1 : goal]

    clock = (sequence["period_id"] - 1) * 45 + sequence["time_seconds"] // 60
    columns = {
        "": range(1, len(sequence) + 1),
        "Time": [f"{int(m)}m{int(s)}s" for m, s in zip(clock, sequence["time_seconds"] % 60)],
        "Action Type": sequence["type_name"],
        "Player": sequence["player_id"].map(season.player_names),
        "Team": sequence["team_id"].map(season.team_names),
    }
    cells = [[title, *map(str, values)] for title, values in columns.items()]
    header, *lines = (" | ".join(row) for row in zip(*([c.ljust(max(map(len, col))) for c in col] for col in cells)))

    colors = np.tile([0.0, 0.0, 0.0, 1.0], (len(sequence), 1))
    first_team = (sequence["team_id"] == sequence["team_id"].iloc[0]).to_numpy()
    located = (sequence["type_name"] != "dribble").to_numpy()
    for rows, colormap in ((first_team & located, plt.cm.Blues), (~first_team & located, plt.cm.Reds)):
        colors[rows] = colormap(np.linspace(0.1, 0.8, rows.sum()))

    ax = matplotsoccer.field(figsize=6.5, show=False)
    for label in (header, "-" * len(header)):
        ax.plot(np.nan, np.nan, color="none", label=label)
    steps = sequence[["type_name", "x", "y", "dx", "dy"]].itertuples(index=False)
    for label, color, (action, x, y, dx, dy) in zip(lines, colors, steps):
        if action == "dribble":
            ax.plot([x, x + dx], [y, y + dy], ":", color=color, linewidth=2, label=label, zorder=ABOVE_PITCH)
            continue
        marker = MARKERS.get(action, "D")
        ax.plot(x, y, marker, markersize=13, color=color, mec="black", label=label, zorder=ABOVE_PITCH)
        if max(abs(dx), abs(dy)) > 1:
            ax.arrow(x, y, dx, dy, head_width=2.55, head_length=2.55, color="black", length_includes_head=True,
                     zorder=ABOVE_PITCH)
    ax.legend(bbox_to_anchor=(1.05, 0.5), loc="center left", prop={"family": "monospace"})
    save(ax.figure, path)


# Learned representation
def representation_figures(model, space, config, output):
    names = space.season.player_names, space.season.team_names
    members = [[find_id(index, name) for name in config[key]] for index, key in zip(names, ("players", "teams"))]
    players, teams = (
        pd.DataFrame(l1_normalize(vectors), columns=model.prototypes)
        for vectors in (space.players(members[0]), space.teams(members[1]))
    )
    receiver = space.players([find_id(names[0], config["receival"]["player"])])
    receiver = pd.DataFrame(l1_normalize(receiver), columns=model.prototypes)

    models = model.location_models, model.dynamic_models
    settings = {"cfg": MixPlusVisConfig(show_single_stage2=False, diff_gamma=0.7), "dpi": DPI, "show": False}
    panels = [(action, symbol(action)) for action in config["prototypes"]]
    show_prototypes(*models, panels, ncols=3, save_path=output / "mixplus_prototypes.png", **settings)

    panels = [(action, symbol(action)) for action in config["differences"]]
    for vectors, name in ((players, "player_style_difference"), (teams, "team_style_difference")):
        show_style_differences(*models, vectors.iloc[0], vectors.iloc[1], panels, cmap="bwr", colorbar=False,
                               save_path=output / f"{name}.png", **settings)

    reds = LinearSegmentedColormap.from_list("bwr_reds", plt.colormaps["bwr"](range(128, 256)))
    panels = [(family, family.replace("_", "-").upper()) for family in config["receival"]["families"]]
    show_receive_branches(models[0], receiver, panels, ncols=3, panel_height=4.137, cmap=reds, colorbar=False,
                          save_path=output / "receive_next_actions.png", **settings)


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", dpi=DPI)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Figures of the data and of the learned representation.")
    parser.add_argument("--config", default="configs/figures.json")
    parser.add_argument("--train", help="directory of the training season")
    parser.add_argument("--test", help="directory of the evaluation season")
    parser.add_argument("--model", help="trained model file")
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    config = load_config(args.config)
    train, test = (load_season(getattr(args, split) or config["data"][split]) for split in ("train", "test"))
    model = load_model(args.model or config["model"])
    output = Path(args.output_dir or config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)

    goal_sequence(test, **config["goal_sequence"], path=output / "snapshot.png")
    with plt.rc_context(FONTS):
        action_types((train, test), config["season_labels"], output / "dist_actiontypes.png")
        [roles] = reconstruct_roles([test])
        representation_figures(model, StyleVectors(test, roles, model.embed(test)), config, output)


if __name__ == "__main__":
    main()
