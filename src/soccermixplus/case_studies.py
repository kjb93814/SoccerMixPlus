import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config
from .data import find_id, load_season
from .evaluation import (
    fuse_rankings,
    player_profiles,
    rank_candidates,
    role_matching_distances,
    role_mixture_distances,
    team_profiles,
)
from .models import load_model
from .roles import reconstruct_roles
from .style import StyleVectors, l1_normalize


# Style-based player retrieval
def similar_players(space, query):
    pool = pd.Index(sorted(space.season.actions["player_id"].unique()), name="player_id")
    styles = l1_normalize(space.players(pool))
    members = pool.get_indexer(query)
    distances = pd.Series(np.abs(styles - styles[members].mean(axis=0)).sum(axis=1), index=pool)
    return distances.drop(query).sort_values(kind="stable")


def player_retrieval(space, cases, shortlist=5):
    names = space.season.player_names
    rows = []
    for case in cases:
        members = [find_id(names, name) for name in case["query"]]
        queries = {name: [player] for name, player in zip(case["query"], members)}
        if len(members) > 1:
            queries["Midpoint"] = members
        for label, query in queries.items():
            ranking = similar_players(space, query)
            ranking = ranking.drop(members, errors="ignore")
            rows.append(
                {
                    "query": label,
                    "signed_player": case["signed"],
                    "rank": ranking.index.get_loc(find_id(names, case["signed"])) + 1,
                    "candidates": len(ranking),
                    "shortlist": ", ".join(names[ranking.index[:shortlist]]),
                }
            )
    return pd.DataFrame(rows)


# Tactical fit against selected matches
def last_matches(season, count):
    sides = [season.games[["game_id", "game_date", side]].set_axis(["game_id", "game_date", "team_id"], axis=1)
             for side in ("home_team_id", "away_team_id")]
    recent = pd.concat(sides).sort_values("game_date", kind="stable").groupby("team_id").tail(count)
    return pd.MultiIndex.from_frame(recent[["team_id", "game_id"]])


def tactical_fit(space, players, teams, matches):
    profiles, tactics = player_profiles(space, players), team_profiles(space, teams, matches)
    mixture = role_mixture_distances(profiles, tactics)
    matching = role_matching_distances(profiles, tactics, compare_empty_roles=False)
    return mixture, matching


def fit_table(names, mixture, matching):
    first, second = rank_candidates(mixture), rank_candidates(matching)
    table = pd.DataFrame(
        {
            "rank": fuse_rankings(first, second)[0],
            "role_mixture_rank": first[0],
            "role_matching_rank": second[0],
            "role_mixture_distance": mixture[0],
            "role_matching_distance": matching[0],
        },
        index=names,
    )
    return table.sort_values("rank")


def rank_teams(space, player, matches, exclude=()):
    teams = sorted(set(space.season.team_names.index) - set(exclude))
    return fit_table(space.season.team_names[teams], *tactical_fit(space, [player], teams, matches))


def rank_players(space, team, players, matches):
    players = sorted(players)
    mixture, matching = tactical_fit(space, players, [team], matches)
    return fit_table(space.season.player_names[players], mixture.T, matching.T)


def run(config):
    season = load_season(config["season"])
    [roles] = reconstruct_roles([season])
    space = StyleVectors(season, roles, load_model(config["model"]).embed(season))

    study = config["tactical_fit"]
    matches = last_matches(season, study["matches"])
    player = find_id(season.player_names, study["player"])
    current = season.minutes_played().query("player_id == @player")["team_id"].unique()
    candidates = [find_id(season.player_names, name) for name in study["candidates"]]
    return {
        "player_retrieval": player_retrieval(space, config["player_retrieval"]).set_index("query"),
        "team_fit": rank_teams(space, player, matches),
        "team_fit_alternatives": rank_teams(space, player, matches, exclude=current),
        "player_fit": rank_players(space, find_id(season.team_names, study["team"]), candidates, matches),
    }


def main():
    parser = argparse.ArgumentParser(description="Retrieval case studies on a single season.")
    parser.add_argument("--config", default="configs/case_studies.json")
    parser.add_argument("--season", help="directory of the season")
    parser.add_argument("--model", help="trained model file")
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    config = load_config(args.config)
    for key in ("season", "model", "output_dir"):
        config[key] = getattr(args, key) or config[key]
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    for name, table in run(config).items():
        table.to_csv(output / f"{name}.csv")
        print(f"\n{name}\n{table.round(4).to_string()}")


if __name__ == "__main__":
    main()
