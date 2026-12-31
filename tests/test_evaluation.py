import numpy as np
import pandas as pd
import pytest

from soccermixplus.evaluation import (
    PlayerProfiles,
    TeamProfiles,
    fuse_rankings,
    rank_candidates,
    retrieval_metrics,
    role_matching_distances,
    role_mixture_distances,
)
from soccermixplus.style import ActionEmbeddings, l1_normalize


def profiles(role_styles, weights, style=(0.5, 0.5)):
    return PlayerProfiles(
        style=np.array([style], dtype=float),
        representative=np.array([[True, True]]),
        weights=np.array([weights], dtype=float),
        role_styles=np.array([role_styles], dtype=float),
    )


def team(styles, observed):
    styles, observed = np.array([styles], dtype=float), np.array([observed])
    return TeamProfiles(styles, observed, styles, observed)


def test_ranking_keeps_the_candidate_order_for_ties():
    np.testing.assert_array_equal(rank_candidates(np.array([[0.2, 0.1, 0.2]])), [[2, 1, 3]])


def test_fusion_breaks_exact_ties_by_the_role_mixture_rank():
    first, second = np.array([[3, 2, 1, 4, 5, 6]]), np.array([[3, 6, 5, 4, 2, 1]])
    fused = fuse_rankings(first, second)
    np.testing.assert_array_equal(fused, [[5, 4, 1, 6, 3, 2]])


def test_metrics():
    metrics = retrieval_metrics([1, 3, 12])
    assert metrics["top1"] == pytest.approx(1 / 3)
    assert metrics["mrr"] == pytest.approx((1 + 1 / 3 + 1 / 12) / 3)
    assert metrics["mrr@10"] == pytest.approx((1 + 1 / 3) / 3)
    assert metrics["ndcg@10"] == pytest.approx((1 + 1 / 2) / 3)
    assert metrics["median_rank"] == 3


def test_role_mixture_uses_the_roles_a_team_shares():
    player = profiles(np.zeros((2, 2)), (0.5, 0.5))
    shared = role_mixture_distances(player, team([[1, 0], [0, 1]], [True, True]))
    single = role_mixture_distances(player, team([[1, 0], [0, 0]], [True, False]))
    absent = role_mixture_distances(player, team(np.zeros((2, 2)), [False, False]))
    assert (shared[0, 0], single[0, 0]) == (0.0, 1.0)
    assert np.isnan(absent[0, 0])


@pytest.mark.parametrize(("compare_empty_roles", "expected"), [(True, 0.25 * 1), (False, 0.25 * 2)])
def test_role_matching_treats_roles_without_actions_as_configured(compare_empty_roles, expected):
    player = profiles([[1, 0], [0, 0]], (0.75, 0.25))
    distances = role_matching_distances(player, team([[1, 0], [0, 1]], [True, True]), compare_empty_roles)
    assert distances[0, 0] == pytest.approx(expected)


def test_role_matching_penalizes_roles_a_team_never_used():
    player = profiles([[1, 0], [0, 1]], (0.75, 0.25))
    for compare_empty_roles in (True, False):
        distances = role_matching_distances(player, team([[1, 0], [0, 0]], [True, False]), compare_empty_roles)
        assert distances[0, 0] == pytest.approx(0.25 * 2)


def test_embeddings_are_summed_by_group():
    embeddings = ActionEmbeddings(np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]]))
    totals = embeddings.aggregate(np.array([1, 1, -1]), minutes=pd.Series([90.0, 90.0]))
    np.testing.assert_allclose(totals, [[0.0, 0.0], [1.5, 0.5]])
    np.testing.assert_allclose(l1_normalize(totals), [[0.0, 0.0], [0.75, 0.25]])
