import numpy as np
import pandas as pd
import pytest

from soccermixplus import ROOT, case_studies, figures, summary
from soccermixplus.compare import compare
from soccermixplus.config import load_config
from soccermixplus.data import load_season
from soccermixplus.models import load_model
from soccermixplus.run import run

SMALL = {
    "location_components": 2,
    "extended_location_components": {"dribble": 3, "pass": 3, "receival": 3},
    "dynamic_components": 2,
}


@pytest.fixture(scope="session")
def outputs(example_config, tmp_path_factory):
    directory = tmp_path_factory.mktemp("outputs")
    for name in ("soccermix_plus", "soccermix"):
        run(example_config(name, directory / name, **SMALL))
    return directory


@pytest.mark.parametrize("name", ["player_vectors", "vaep"])
def test_baselines(example_config, tmp_path, name):
    metrics = run(example_config(name, tmp_path))
    assert metrics["ndcg@10"].between(0, 1).all()
    assert {path.name for path in tmp_path.iterdir()} == {
        "config.json", "model.pkl", "player_identification.csv", "team_retrieval.csv", "metrics.csv",
    }


def test_soccermix_plus_learns_prototypes(outputs, example_data):
    model = load_model(outputs / "soccermix_plus" / "model.pkl")
    memberships = model.transform(load_season(example_data / "test").actions)
    mass = np.asarray(memberships.sum(axis=1)).ravel()
    assert memberships.shape[1] == len(model.prototypes) == len(set(model.prototypes))
    assert any(name.startswith("receival_0__next_pass") for name in model.prototypes)
    assert mass.max() <= 1 + 1e-9
    assert (mass > 0.99).mean() > 0.8


def test_saved_model_reproduces_the_evaluation(outputs, example_config, tmp_path):
    stored = pd.read_csv(outputs / "soccermix" / "metrics.csv")
    repeated = run(example_config("soccermix", outputs / "soccermix", **SMALL), evaluate_only=True)
    pd.testing.assert_frame_equal(stored, repeated)


def test_training_does_not_depend_on_the_number_of_workers(outputs, example_config, tmp_path):
    run(example_config("soccermix", tmp_path, **SMALL, workers=1))
    for name in ("player_identification.csv", "team_retrieval.csv", "metrics.csv"):
        assert (tmp_path / name).read_text() == (outputs / "soccermix" / name).read_text()


def test_comparison(outputs):
    table = compare(outputs / "soccermix", outputs / "soccermix_plus", iterations=1000)
    assert table["group"].tolist() == ["all", "non_transfer", "transfer"]
    np.testing.assert_allclose(table["difference"], table["proposed"] - table["baseline"])
    assert (table["ci_low"] <= table["ci_high"]).all()


def test_case_studies(outputs, example_data):
    config = load_config(ROOT / "configs" / "example" / "case_studies.json")
    config.update(season=example_data / "train", model=outputs / "soccermix_plus" / "model.pkl")
    tables = case_studies.run(config)
    assert tables["player_retrieval"]["candidates"].tolist() == [55, 54, 54, 54]
    assert sorted(tables["team_fit"]["rank"]) == [1, 2, 3, 4]
    assert len(tables["team_fit_alternatives"]) == 3
    assert len(tables["player_fit"]) == len(config["tactical_fit"]["candidates"])


def test_figures(outputs, example_data, tmp_path, monkeypatch):
    monkeypatch.setattr(figures, "DPI", 30)
    config = ROOT / "configs" / "example" / "figures.json"
    options = {
        "--config": config,
        "--train": example_data / "train",
        "--test": example_data / "test",
        "--model": outputs / "soccermix_plus" / "model.pkl",
        "--output-dir": tmp_path,
    }
    monkeypatch.setattr("sys.argv", ["figures", *(str(item) for option in options.items() for item in option)])
    figures.main()
    assert {path.stem for path in tmp_path.glob("*.png")} == {
        "snapshot", "dist_actiontypes", "mixplus_prototypes", "receive_next_actions",
        "player_style_difference", "team_style_difference",
    }


def test_summary(example_data):
    season = load_season(example_data / "train")
    assert summary.overview(season)["matches"] == 12
    assert summary.post_receival_families(season)["percent"].sum() == pytest.approx(100)
    assert summary.actions_per_match(season)["mean"].sum() == pytest.approx(len(season.actions) / 12)
