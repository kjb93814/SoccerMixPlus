import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluation import discounted_gain


def compare(baseline, proposed, iterations=50_000, seed=814):
    baseline, proposed = (
        pd.read_csv(Path(directory) / "team_retrieval.csv", index_col="player_id") for directory in (baseline, proposed)
    )
    if not baseline.index.equals(proposed.index):
        raise ValueError("The two runs were evaluated on different players")

    groups = {
        "all": np.ones(len(proposed), dtype=bool),
        "non_transfer": ~proposed["transfer"].to_numpy(),
        "transfer": proposed["transfer"].to_numpy(),
    }
    gains = [discounted_gain(run["position_aware"].to_numpy()) for run in (baseline, proposed)]
    rng, rows = np.random.default_rng(seed), []
    for name, members in groups.items():
        reference, candidate = (gain[members] for gain in gains)
        difference = candidate - reference
        samples = difference[rng.integers(0, len(difference), size=(iterations, len(difference)))].mean(axis=1)
        low, high = np.quantile(samples, [0.025, 0.975])
        rows.append(
            {
                "group": name,
                "n": len(difference),
                "baseline": reference.mean(),
                "proposed": candidate.mean(),
                "difference": difference.mean(),
                "ci_low": low,
                "ci_high": high,
            }
        )
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Paired bootstrap of the position-aware NDCG@10 of two runs.")
    parser.add_argument("--baseline", required=True, help="output directory of the reference run")
    parser.add_argument("--proposed", required=True, help="output directory of the compared run")
    parser.add_argument("--iterations", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=814)
    parser.add_argument("--output", default="outputs/comparison.csv")
    args = parser.parse_args()

    table = compare(args.baseline, args.proposed, args.iterations, args.seed)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
