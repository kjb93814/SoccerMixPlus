import argparse
import json
from pathlib import Path

import pandas as pd

from .config import load_config
from .data import load_season
from .evaluation import identify_players, player_cohort, retrieval_metrics, retrieve_teams
from .models import build_model, load_model, save_model
from .roles import reconstruct_roles
from .style import StyleVectors


def run(config, evaluate_only=False):
    output = Path(config["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    seasons = [load_season(config["data"][split]) for split in ("train", "test")]
    if evaluate_only:
        model = load_model(output / "model.pkl")
    else:
        model = build_model(config["model"]).fit(seasons[0])
        save_model(model, output / "model.pkl")

    roles = reconstruct_roles(seasons)
    train, test = (StyleVectors(season, role, model.embed(season)) for season, role in zip(seasons, roles))
    settings = config["evaluation"]
    cohort = player_cohort(*seasons, settings["min_minutes"])
    identification = identify_players(train, test, cohort, settings["normalize_identification"])
    retrieval = retrieve_teams(train, test, cohort, settings["compare_empty_roles"])
    metrics = summarize(identification, retrieval)

    identification.to_csv(output / "player_identification.csv")
    retrieval.to_csv(output / "team_retrieval.csv")
    metrics.to_csv(output / "metrics.csv", index=False)
    return metrics


def summarize(identification, retrieval):
    groups = {
        "all": retrieval,
        "non_transfer": retrieval[~retrieval["transfer"]],
        "transfer": retrieval[retrieval["transfer"]],
    }
    rows = [{"evaluation": "player_identification", "group": "all", **retrieval_metrics(identification)}]
    for view in ("team_wide", "position_aware"):
        for name, group in groups.items():
            rows.append({"evaluation": view, "group": name, **retrieval_metrics(group[view])})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Train a representation and evaluate it on the following season.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--train", help="directory of the training season")
    parser.add_argument("--test", help="directory of the evaluation season")
    parser.add_argument("--output-dir")
    parser.add_argument("--workers", type=int)
    parser.add_argument("--evaluate-only", action="store_true", help="reuse the model stored in the output directory")
    args = parser.parse_args()

    config = load_config(args.config)
    for split in ("train", "test"):
        config["data"][split] = getattr(args, split) or config["data"][split]
    config["output_dir"] = args.output_dir or config["output_dir"]
    if args.workers and "workers" in config["model"]:
        config["model"]["workers"] = args.workers
    print(run(config, args.evaluate_only).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
