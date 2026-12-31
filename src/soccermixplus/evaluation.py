from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances

from .roles import ROLES
from .style import l1_normalize

ABSENT_ROLE_DISTANCE = 2.0


@dataclass
class PlayerProfiles:
    style: np.ndarray
    representative: np.ndarray
    weights: np.ndarray
    role_styles: np.ndarray


@dataclass
class TeamProfiles:
    mixture: np.ndarray
    mixture_observed: np.ndarray
    matching: np.ndarray
    matching_observed: np.ndarray


def player_cohort(train, test, min_minutes):
    seasons = []
    for season in (train, test):
        summary = season.minutes_played().groupby("player_id").agg(
            minutes=("minutes_played", "sum"), team=("team_id", "first"), teams=("team_id", "nunique")
        )
        eligible = (summary["minutes"] >= min_minutes) & (summary["teams"] == 1)
        seasons.append(summary[eligible & summary.index.isin(season.actions["player_id"])])
    cohort = seasons[0].add_suffix("_train").join(seasons[1].add_suffix("_test"), how="inner").sort_index()
    return cohort.assign(transfer=cohort["team_train"] != cohort["team_test"])


# Player de-anonymization
def identify_players(train, test, cohort, normalize):
    players = cohort.index[~cohort["transfer"]]
    vectors = [space.players(players) for space in (train, test)]
    if normalize:
        vectors = [l1_normalize(matrix) for matrix in vectors]
    ranks = rank_candidates(pairwise_distances(*vectors, metric="manhattan"))
    return pd.Series(np.diag(ranks), index=players, name="rank")


# Team-player tactical fit
def player_profiles(space, players, representative_roles=3):
    players = pd.Index(players, name="player_id")
    mixture, matching = (
        view.segments[view.segments["player_id"].isin(players)] for view in (space.roles.mixture, space.roles.matching)
    )

    seconds = role_table(mixture.groupby(["player_id", "role"])["seconds"].sum(), players)
    order = np.argsort(-seconds, axis=1, kind="stable")[:, :representative_roles]
    representative = np.zeros(seconds.shape, dtype=bool)
    np.put_along_axis(representative, order, True, axis=1)

    appearances = matching[["player_id", "role", "game_id"]].drop_duplicates().groupby(["player_id", "role"]).size()
    minutes = matching.groupby(["player_id", "role"])["seconds"].sum() / 60.0
    vectors = l1_normalize(space.aggregate(minutes, role=space.roles.matching.action_roles))
    return PlayerProfiles(
        style=l1_normalize(space.players(players)),
        representative=representative & (seconds > 0),
        weights=l1_normalize(role_table(appearances, players)),
        role_styles=role_array(vectors, minutes.index, players)[0],
    )


def team_profiles(space, teams, matches=None):
    teams = pd.Index(teams, name="team_id")
    selected = []
    for view in (space.roles.mixture, space.roles.matching):
        segments, action_roles = view.segments, view.action_roles
        if matches is not None:
            segments = segments[pd.MultiIndex.from_frame(segments[["team_id", "game_id"]]).isin(matches)]
            actions = pd.MultiIndex.from_frame(space.season.actions[["team_id", "game_id"]])
            action_roles = np.where(actions.isin(matches), action_roles, -1)
        selected.append((segments, action_roles))

    (mixture, mixture_roles), (matching, matching_roles) = selected
    minutes = mixture.groupby(["team_id", "role"])["seconds"].sum() / 60.0
    mixture_styles = l1_normalize(space.aggregate(minutes, role=mixture_roles))
    mixture_index = minutes.index

    minutes = matching.groupby(["team_id", "game_id", "role", "player_id"])["seconds"].sum() / 60.0
    vectors = l1_normalize(space.aggregate(minutes, role=matching_roles))
    matching_styles = pd.DataFrame(vectors, index=minutes.index)
    for levels in (["team_id", "game_id", "role"], ["team_id", "role"]):
        means = matching_styles.groupby(level=levels).mean()
        matching_styles = pd.DataFrame(l1_normalize(means), index=means.index)

    return TeamProfiles(
        *role_array(mixture_styles, mixture_index, teams),
        *role_array(matching_styles.to_numpy(), matching_styles.index, teams),
    )


def role_table(values, entities):
    table = values.unstack(fill_value=0).reindex(index=entities, columns=range(len(ROLES)), fill_value=0)
    return table.to_numpy(float)


def role_array(vectors, index, entities):
    styles = np.zeros((len(entities), len(ROLES), vectors.shape[1]))
    observed = np.zeros(styles.shape[:2], dtype=bool)
    rows, roles = entities.get_indexer(index.get_level_values(0)), index.get_level_values("role")
    known = rows >= 0
    styles[rows[known], roles[known]] = vectors[known]
    observed[rows[known], roles[known]] = True
    return styles, observed


def role_mixture_distances(players, teams):
    distances = np.full((len(players.style), len(teams.mixture)), np.nan)
    for p, style in enumerate(players.style):
        for t, styles in enumerate(teams.mixture):
            available = players.representative[p] & teams.mixture_observed[t]
            if available.any():
                distances[p, t] = np.abs(style - l1_normalize(styles[available].mean(axis=0))).sum()
    return distances


def role_matching_distances(players, teams, compare_empty_roles):
    distances = np.empty((len(players.style), len(teams.matching)))
    for p, styles in enumerate(players.role_styles):
        for t, team_styles in enumerate(teams.matching):
            present = teams.matching_observed[t]
            if not compare_empty_roles:
                present = present & styles.any(axis=1) & team_styles.any(axis=1)
            role_distances = np.where(present, np.abs(styles - team_styles).sum(axis=1), ABSENT_ROLE_DISTANCE)
            distances[p, t] = players.weights[p] @ role_distances
    return distances


def retrieve_teams(train, test, cohort, compare_empty_roles):
    teams = pd.Index(sorted(test.season.actions["team_id"].unique()), name="team_id")
    players = player_profiles(train, cohort.index)
    candidates = team_profiles(test, teams)
    team_wide = pairwise_distances(players.style, l1_normalize(test.teams(teams)), metric="manhattan")
    mixture = role_mixture_distances(players, candidates)
    matching = role_matching_distances(players, candidates, compare_empty_roles)
    rankings = {
        "team_wide": rank_candidates(team_wide),
        "position_aware": fuse_rankings(rank_candidates(mixture), rank_candidates(matching)),
    }
    observed = teams.get_indexer(cohort["team_test"])
    ranks = {name: ranking[np.arange(len(cohort)), observed] for name, ranking in rankings.items()}
    return pd.DataFrame(ranks, index=cohort.index).assign(transfer=cohort["transfer"])


# Ranking
def rank_candidates(distances):
    order = np.argsort(distances, axis=1, kind="stable")
    ranks = np.empty_like(order)
    np.put_along_axis(ranks, order, np.arange(1, order.shape[1] + 1)[None], axis=1)
    return ranks


def fuse_rankings(first, second):
    fused = np.empty_like(first)
    for row, (a, b) in enumerate(zip(first.tolist(), second.tolist())):
        scores = [Fraction(1, i) + Fraction(1, j) for i, j in zip(a, b)]
        order = sorted(range(len(scores)), key=lambda c: (-scores[c], a[c], b[c], c))
        fused[row, order] = range(1, len(order) + 1)
    return fused


def retrieval_metrics(ranks, cutoff=10):
    ranks = np.asarray(ranks)
    top = ranks <= cutoff
    return {
        "n": len(ranks),
        **{f"top{k}": np.mean(ranks <= k) for k in (1, 3, 5, 10)},
        "mrr": np.mean(1.0 / ranks),
        f"mrr@{cutoff}": np.mean(top / ranks),
        f"ndcg@{cutoff}": np.mean(discounted_gain(ranks, cutoff)),
        "mean_rank": np.mean(ranks),
        "median_rank": np.median(ranks),
    }


def discounted_gain(ranks, cutoff=10):
    return np.where(ranks <= cutoff, 1.0 / np.log2(ranks + 1.0), 0.0)
