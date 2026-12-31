from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import socceraction.atomic.vaep.features as fs

TABLES = ("games", "players", "teams", "player_games", "atomic_actiontypes")

MERGED_TYPES = {"corner": "corner", "freekick": "freekick", "keeper": "keeper_catch"}

FIXED_LOCATIONS = {
    "goalkick": (5.0, 34.0),
    "goal": (105.0, 34.0),
    "owngoal": (0.0, 34.0),
    "shot_penalty": (94.0, 34.0),
}

NEXT_FAMILIES = {
    "next_pass": ("pass",),
    "next_carry": ("dribble", "take_on"),
    "next_attack": ("cross", "shot"),
    "next_receive": ("bad_touch", "receival"),
    "next_stop": ("foul", "goal", "offside", "out", "owngoal", "red_card", "yellow_card", "none"),
    "next_clearance": ("clearance",),
    "next_restart": ("corner", "freekick", "goalkick", "shot_penalty", "throw_in"),
    "next_duel": ("interception", "tackle"),
    "next_keeper": ("keeper_catch",),
    "next_other": (),
}


@dataclass
class Season:
    directory: Path
    games: pd.DataFrame
    players: pd.DataFrame
    teams: pd.DataFrame
    player_games: pd.DataFrame
    action_types: pd.DataFrame
    raw_actions: pd.DataFrame
    actions: pd.DataFrame

    @property
    def player_names(self):
        return self.players.set_index("player_id")["player_name"]

    @property
    def team_names(self):
        return self.teams.set_index("team_id")["team_name"]

    def minutes_played(self):
        return self.player_games[self.player_games["game_id"].isin(self.games["game_id"])]

    def team_matches(self):
        return self.actions[["team_id", "game_id"]].drop_duplicates()


def load_season(directory):
    directory = Path(directory)
    with pd.HDFStore(directory / "atomic_spadl.h5", mode="r") as store:
        tables = {name: store[name] for name in TABLES}
        keys = set(store.keys())
        games = tables["games"]
        games = games[[f"/atomic_actions/game_{i}" in keys for i in games["game_id"]]].reset_index(drop=True)
        matches = [store[f"atomic_actions/game_{i}"] for i in games["game_id"]]
    raw_actions = pd.concat(matches, ignore_index=True)
    return Season(
        directory=directory,
        games=games,
        players=tables["players"],
        teams=tables["teams"],
        player_games=tables["player_games"],
        action_types=tables["atomic_actiontypes"],
        raw_actions=raw_actions,
        actions=prepare_actions(raw_actions, games, tables["atomic_actiontypes"]),
    )


def prepare_actions(raw_actions, games, action_types):
    home = games.set_index("game_id")["home_team_id"]
    matches = []
    for game_id, match in raw_actions.groupby("game_id", sort=False):
        match = match.fillna({"dx": 0.0, "dy": 0.0})
        [match] = fs.play_left_to_right([match], home[game_id])
        interval = match["time_seconds"].shift(-1) - match["time_seconds"]
        interval = interval.where(interval >= 0)
        match["tempo"] = interval.fillna(interval.mean())
        matches.append(match)
    actions = pd.concat(matches, ignore_index=True)

    names = actions["type_id"].map(action_types.set_index("type_id")["type_name"])
    for pattern, merged in MERGED_TYPES.items():
        names = names.mask(names.str.contains(pattern), merged)
    actions["type_name"] = names

    for action, (x, y) in FIXED_LOCATIONS.items():
        actions.loc[names == action, ["x", "y"]] = x, y
    out = names == "out"
    actions.loc[out, "y"] = np.where(actions.loc[out, "y"] > 34.0, 68.0, 0.0)

    family = {action: name for name, group in NEXT_FAMILIES.items() for action in group}
    following = names.groupby([actions["game_id"], actions["period_id"]], sort=False).shift(-1)
    actions["next_family"] = following.fillna("none").map(family).fillna("next_other")
    return add_movement(actions)


def find_id(names, name):
    matches = names.index[names == name]
    if len(matches) != 1:
        raise ValueError(f"{len(matches)} entries are named {name!r}")
    return matches[0]


def add_movement(actions):
    movement = fs.movement_polar(actions)
    return actions.assign(distance=movement["mov_d_a0"], angle=movement["mov_angle_a0"])


def add_training_noise(actions, seed, scale=1.0):
    rng = np.random.RandomState(seed)
    actions = actions.copy()
    own_goal = actions["type_name"] == "owngoal"
    for rows in (~own_goal, own_goal):
        for column in ("x", "y"):
            actions.loc[rows, column] += rng.normal(0.0, scale, rows.sum())
    for column in ("dx", "dy"):
        actions[column] += rng.normal(0.0, scale, len(actions))
    return add_movement(actions)
