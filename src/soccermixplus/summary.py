import argparse
from pathlib import Path

import pandas as pd

from .data import load_season


def overview(season):
    actions = season.actions
    return pd.Series(
        {
            "matches": actions["game_id"].nunique(),
            "actions": len(actions),
            "action_types": actions["type_name"].nunique(),
            "players": actions["player_id"].nunique(),
            "teams": actions["team_id"].nunique(),
        }
    )


def post_receival_families(season):
    counts = season.actions.loc[season.actions["type_name"] == "receival", "next_family"].value_counts()
    return pd.DataFrame({"count": counts, "percent": 100 * counts / counts.sum()})


def actions_per_match(season):
    counts = season.actions.groupby(["game_id", "type_name"]).size().unstack(fill_value=0)
    return counts.agg(["mean", "std"]).T.sort_values("mean", ascending=False)


def main():
    parser = argparse.ArgumentParser(description="Descriptive statistics of the seasons.")
    parser.add_argument("--seasons", nargs="+", default=["data/2023", "data/2024"])
    parser.add_argument("--output-dir", default="outputs/summary")
    args = parser.parse_args()

    seasons = {Path(directory).name: load_season(directory) for directory in args.seasons}
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for statistic in (overview, post_receival_families, actions_per_match):
        table = pd.concat({name: statistic(season) for name, season in seasons.items()}, axis=1)
        table.to_csv(output / f"{statistic.__name__}.csv")
        print(f"\n{statistic.__name__}\n{table.round(2).to_string()}")


if __name__ == "__main__":
    main()
