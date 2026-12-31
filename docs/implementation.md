# Implementation details

This document complements Sections 3 and 4 of the paper. All settings mentioned here are stored in `configs/`.

## Preprocessing (`data.py`)

**Conversion.** Opta events are converted into SPADL and Atomic-SPADL with the copy of Socceraction 1.5.3 in `src/ext/socceraction`, which differs from the original as follows:

- Event times are computed from the time stamps, relative to the first event of each period.
- A save with qualifier 94 (a shot blocked by an outfield player) is not counted as a goalkeeper action.
- A deflected pass keeps its original end location.
- A clearance followed by a corner does not create an additional interception or receival.

**Orientation.** All actions are turned so that the acting team plays from left to right.

**Action types.** All corner, free-kick, and goalkeeper variants are merged into `corner`, `freekick`, and `keeper_catch`. As in SoccerMix, actions with a fixed place receive constant coordinates: goal kicks (5, 34), goals (105, 34), own goals (0, 34), and penalties (94, 34). Actions of type `out` are placed on the nearer touchline (y = 0 or y = 68).

**Tempo.** The tempo is the time until the next action. The last action of a period has no such time and receives the mean of its match.

**Direction.** The direction is the angle of (Δx, Δy). It is 0 if Δy = 0, as in Socceraction.

**Subsequent action.** Every action is assigned the family of the next action within the same period (Table 1). The last action of a period belongs to `next_stop`. Two further families, `next_duel` (interceptions and tackles) and `next_keeper` (goalkeeper actions), never follow a receival and are used only by the tempo reference.

## SoccerMix+ (`models/mixture.py`)

**Training noise.** Gaussian noise with a standard deviation of 1 m is added to x, y, Δx, and Δy of the training season only. Distance and direction are computed afterwards.

**Logarithms.** The constant ε of the log-distance and the log-tempo is 10⁻⁶.

**Tempo reference.** The reference is the median log-tempo for each action type, subsequent-action family, and zone (halves of the pitch in both directions) of the training season. The overall median is used for unseen combinations.

**Outlier filters.** The local outlier factor is applied twice and stored for inference, with max(5, min(20, n − 1)) neighbors and the automatic threshold of scikit-learn:

- to the locations of each action type;
- to (sin θ, cos θ, δ) or (sin θ, cos θ, δ, η) for each location component, after robust scaling with parameters estimated from all training actions. Actions whose membership is at most 10⁻⁴ are disregarded.

A filter requires at least ten actions. Actions rejected by a filter have zero membership, so the memberships of an action can sum to less than one.

**Estimation.** Every mixture is initialized with k-means (ten starts, weighted by the parent membership) and fitted with at most 100 EM iterations. The algorithm stops when the log-likelihood increases by no more than 10⁻⁶. Covariances and variances are regularized with 10⁻⁶, and the mean resultant length is capped at 0.99.

**Number of components.** All mixtures with 1 to 20 components are fitted, or 1 to 40 for the locations of passes, dribbles, and receivals. For each parent, the mixture with the lowest BIC is selected:

```text
BIC = p · log(n) − 2ℓ
```

Here n is the sum of the parent memberships and ℓ is the weighted log-likelihood. As in the SoccerMix implementation, p counts the parameters of all components except the first: 6 for a location, 2 for a direction, 6 for direction and distance (4 if factorized), and 11 for direction, distance, and tempo (6 if factorized).

**Receivals.** Each location component of the receivals is split by the subsequent-action family. A branch exists if it was observed in the training season.

**SoccerMix baseline.** `configs/soccermix.json` uses the same code with location and direction for all action types, without distance, tempo, and the split of receivals. The number of components is selected in the same way, separately for each parent; the integer programs of the original implementation are not used.

**Ablations.** Each file in `configs/ablations` inherits `soccermix_plus.json` and changes one design choice:

| Ablation | Configuration | Change |
|---|---|---|
| Abl-NO_LOF | `no_lof.json` | no outlier filters |
| Abl-NO_TEMPO | `no_tempo.json` | passes and dribbles without tempo |
| Abl-FACT_DENSITY | `fact_density.json` | distance and tempo independent of direction and of each other |
| Abl-NO_RECEIVAL_SPLIT | `no_receival_split.json` | receivals not split by the subsequent action |
| Abl-UNIFORM_DTD | `uniform_dtd.json` | direction, distance, and tempo for all ten directional action types |
| Abl-UNADJ_TEMPO | `unadj_tempo.json` | log-tempo without the reference |
| Abl-DIR_ONLY | `dir_only.json` | direction only |

## Other baselines

**Player Vectors** (`models/player_vectors.py`). Heatmaps of shots, crosses, dribbles, and passes are counted on a 50 × 50 grid, scaled to 90 minutes, and smoothed with a Gaussian filter (σ = 3 cells). Passes use start and end locations. Non-negative matrix factorization (NNDSVD initialization, at most 1,000 iterations) is fitted to the 221 players with at least 900 minutes in 2023. Heatmaps of the 2024 players, the teams, and the roles are projected onto these components without refitting. Player identification compares the coefficients per 90 minutes; tactical fit compares L1-normalized coefficients.

**VAEP** (`models/vaep.py`). The features are those of Atomic-VAEP for the last three actions, including the current one: action type, body part, goal score, location, polar coordinates, movement, direction, team, time, and time difference. Two XGBoost classifiers (100 trees, depth 3, learning rate 0.1) estimate the probabilities of scoring and conceding and are trained on all actions of 2023. The value of an action is stored in one of 66 dimensions, given by its type (33) and its sign.

## Evaluation (`evaluation.py`)

**Players.** Both evaluations use players with at least 900 minutes and exactly one team in each season (118 players). Player identification uses the 95 players who stayed with their team.

**Player identification.** The rank of a player is the position of the same player when all 95 players of 2024 are sorted by the Manhattan distance to the vector of 2023.

**Tactical fit.** The 12 teams of 2024 are the candidates, and the player's team in 2024 is the target. The team-wide comparison and the two role-based views follow Eq. 27 and Appendix A; [role_reconstruction.md](role_reconstruction.md) covers roles and missing observations. Ranks of the two views are combined by reciprocal rank fusion, computed with exact fractions. Ties are resolved by the role-mixture rank, then the role-matching rank, and then the team identifier.

**Metrics.** With one relevant item, NDCG@10 is the mean of 1 / log₂(rank + 1) for ranks up to 10 and 0 otherwise. MRR@10 is cut off in the same way.

**Paired bootstrap** (`compare.py`). Players are resampled 50,000 times within each cohort. The interval is given by the 2.5% and 97.5% quantiles of the mean difference in NDCG@10.

## Case studies (`case_studies.py`)

All case studies use the 2023 season only.

- **Style-based retrieval (Tables 7–8).** The pool contains all 387 players with actions in 2023, without a minimum playing time. A blended query is the mean of two normalized vectors. All query players of a case are removed from the candidates.
- **Tactical fit (Section 5.3).** The profile of a team is built from its last five league matches of the season and compared with the season-long profile of a player, using the same role-based views and rank fusion as above. The 38 forwards played at least 900 minutes in 2023 and never for Jeonbuk; they are listed in `configs/case_studies.json`.

## Reproducibility

Every random step uses the seed 814. The results do not depend on the number of processes. The figures use the font Times New Roman; Matplotlib substitutes another font if it is not installed.
