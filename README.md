# SoccerMix+

This repository provides the research implementation of **SoccerMix+: Fusing Spatio-Dynamic Action Characteristics Beyond Location and Direction for Fine-grained Player Embedding**. It covers the proposed model, the three baselines, the seven ablations, both evaluations, and the case studies.

![Prototypical actions learned by SoccerMix+](figures/mixplus_prototypes.png)

*Prototypical actions learned from one season. Ellipses show where actions start and arrows show their direction. For passes and dribbles, a longer arrow means a greater distance and a thicker arrow a shorter time to the next event.*

## Abstract (under review)

Advances in sports technology and artificial intelligence (AI) have increased the demand for interpretable representations of player behavior to support performance analysis and recruitment. Match event streams provide records of on-ball actions, yet existing playing-style representations often emphasize action locations and movement directions, overlooking distinctions in how actions unfold. To address this limitation, we propose SoccerMix+, an unsupervised framework that extends SoccerMix through fine-grained spatio-dynamic and contextual action representation. Using hierarchical mixture models estimated with the expectation–maximization (EM) algorithm, SoccerMix+ integrates action-dependent movement distance and context-adjusted inter-event tempo, models their direction-conditioned relationships, and distinguishes receivals by subsequent action families. Probabilistic action memberships are aggregated into interpretable, reusable playing-style vectors for players and teams. For empirical validation, we train on match events from one season of a professional soccer league and evaluate on unseen data from the following season through cross-season player de-anonymization and a retrospective, position-aware team–player tactical-fit evaluation. The latter combines role-mixture and role-matching comparisons. Compared with SoccerMix, top-1 accuracy improves from 46.32% to 52.63% for player identification and from 38.14% to 45.76% for team retrieval; the latter's normalized discounted cumulative gain at cutoff ten (NDCG@10) increases from 0.6481 to 0.6896. Comparisons with established baselines and ablation studies support the value of finer action representations. This study makes three contributions. First, it advances interpretable action representation beyond location and direction. Second, it complements player de-anonymization with a position-aware evaluation of team–player alignment. Third, retrospective case studies demonstrate how customized style queries support scouting and team–player retrieval without retraining.

## Installation

Python 3.10 or later is required. The bundled version of Socceraction does not support pandas 3.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps
```

## Data

The study uses Opta (Stats Perform) match event data of K League 1, the top division of professional soccer in South Korea: 610,724 actions from 228 matches of the 2023 season for training and 612,934 actions from 227 matches of the 2024 season for evaluation. These data are proprietary and cannot be redistributed, so the repository contains neither the match data nor the trained models. The commands below reproduce the paper when they are run on the same data; [data/README.md](data/README.md) describes the expected files.

A script writes two small seasons of randomly generated matches in the same format, so that every command can be tried without the original data. The generated matches are unrelated to real ones, and their results only show that the code runs.

## Execution

Run the pipeline on the generated example:

```bash
python scripts/make_example_data.py
python -m soccermixplus.run --config configs/example/soccermix_plus.json
python -m soccermixplus.case_studies --config configs/example/case_studies.json
python -m soccermixplus.figures --config configs/example/figures.json
```

Reproduce the paper after placing the two seasons in `data/2023` and `data/2024`:

| Paper | Command |
|---|---|
| Tables 1–2 | `python -m soccermixplus.summary` |
| Tables 3–4 | `python -m soccermixplus.run --config configs/soccermix_plus.json`<br>and likewise `soccermix.json`, `player_vectors.json`, and `vaep.json` |
| Table 5 | `python -m soccermixplus.compare --baseline outputs/soccermix --proposed outputs/soccermix_plus` |
| Table 6 | `python -m soccermixplus.run --config configs/ablations/no_lof.json`<br>and likewise the other six files in `configs/ablations` |
| Tables 7–8, Section 5.3 | `python -m soccermixplus.case_studies` |
| Figures 3, 4, and 6–9 | `python -m soccermixplus.figures` |

The case studies and the figures use the model trained with `configs/soccermix_plus.json`. The other figures of the paper are conceptual illustrations.

Paths, the output directory, and the number of processes can be overridden:

```bash
python -m soccermixplus.run \
  --config configs/soccermix_plus.json \
  --train /path/to/2023 \
  --test /path/to/2024 \
  --output-dir outputs/run_01 \
  --workers 8
```

Training SoccerMix+ takes about 12 minutes with eight processes on a 12-core laptop. The option `--evaluate-only` repeats an evaluation with the stored model.

## Outputs

Each run writes the resolved configuration, the trained model, the rank of every player in both evaluations, and the summary metrics.

## Results

| Model | Player identification, Top-1 | Player identification, NDCG@10 | Tactical fit, Top-1 | Tactical fit, NDCG@10 |
|---|:---:|:---:|:---:|:---:|
| **SoccerMix+** | **0.5263** | **0.6996** | **0.4576** | **0.6896** |
| SoccerMix | 0.4632 | 0.6665 | 0.3814 | 0.6481 |
| Player Vectors (NMF) | 0.3684 | 0.5664 | 0.2034 | 0.5254 |
| VAEP | 0.2316 | 0.4638 | 0.1186 | 0.4642 |

In player identification, the 2023 style of a player is used to find the same player among 95 players in the 2024 data. In tactical fit, the 12 teams of 2024 are ranked for each of 118 players by the position-aware comparison.

Each dimension of a style vector is a prototypical action, so the difference between two players can be read on the pitch. Red patterns have a greater weight for Yang Min-hyuk and blue patterns for Stefan Mugoša in the 2024 season:

![Difference in playing style between two players](figures/player_style_difference.png)

The same vectors describe teams, here Ulsan HD FC (red) and Jeonbuk Hyundai Motors (blue):

![Difference in playing style between two teams](figures/team_style_difference.png)

Receivals are distinguished by the action that follows, shown here for Yang Min-hyuk:

![Receivals by the following action](figures/receive_next_actions.png)

## Documentation

- [docs/implementation.md](docs/implementation.md): preprocessing, models, baselines, evaluation, and case studies
- [docs/role_reconstruction.md](docs/role_reconstruction.md): reconstruction of the 24 position–side roles
- [data/README.md](data/README.md): expected data

The tests run on the generated example with `pip install pytest` and `python -m pytest`.

## Third-party code

`src/ext` contains [Socceraction](https://github.com/ML-KULeuven/socceraction), [SoccerMix](https://github.com/ML-KULeuven/soccermix), and [playervectors](https://github.com/raphaelsenn/playervectors), partly modified and extended for this study. Each is distributed under its own MIT license.

## Acknowledgements

SoccerMix+ extends [SoccerMix](https://github.com/ML-KULeuven/soccermix) and draws extensively on both the original paper and its public code. We express our sincere respect and gratitude to the authors, Tom Decroos, Maaike Van Roy, and Jesse Davis, whose work is the foundation of this study.

> T. Decroos, M. Van Roy, and J. Davis. [SoccerMix: Representing Soccer Actions with Mixture Models](https://doi.org/10.1007/978-3-030-67670-4_28). *ECML PKDD 2020*, pp. 459–474.
