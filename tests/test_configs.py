import pytest

from soccermixplus import ROOT
from soccermixplus.config import load_config
from soccermixplus.models import build_model
from soccermixplus.models.mixture import HierarchicalMixture

CONFIGS = ROOT / "configs"
FULL = {"cross": "direction", "shot": "direction_distance", "clearance": "direction_distance"}
FULL |= dict.fromkeys(("pass", "dribble"), "direction_distance_tempo")
FULL |= dict.fromkeys(("corner", "freekick", "goalkick", "shot_penalty", "throw_in"), "direction")

ABLATIONS = {
    "dir_only": {"groups": dict.fromkeys(FULL, "direction")},
    "no_tempo": {"groups": FULL | dict.fromkeys(("pass", "dribble"), "direction_distance")},
    "uniform_dtd": {"groups": dict.fromkeys(FULL, "direction_distance_tempo")},
    "fact_density": {"density": "factorized"},
    "unadj_tempo": {"tempo": "raw"},
    "no_receival_split": {"receival_split": False},
    "no_lof": {"outlier_filter": False},
}


def settings(name):
    model = vars(build_model(load_config(CONFIGS / f"{name}.json")["model"]))
    moving = {action: group for action, group in model["groups"].items() if group != "location"}
    return {**model, "groups": moving}


@pytest.mark.parametrize("path", sorted(CONFIGS.rglob("*.json")), ids=lambda path: str(path.relative_to(CONFIGS)))
def test_config_is_complete(path):
    config = load_config(path)
    assert config["output_dir"].startswith("outputs/")
    if isinstance(config["model"], dict):
        build_model(config["model"])
        assert set(config["evaluation"]) == {"min_minutes", "normalize_identification", "compare_empty_roles"}


@pytest.mark.parametrize("name", ABLATIONS)
def test_ablation_changes_one_choice(name):
    reference, ablation = settings("soccermix_plus"), settings(f"ablations/{name}")
    assert reference["groups"] == FULL
    assert {key: value for key, value in ablation.items() if value != reference[key]} == ABLATIONS[name]


def test_ablations_cover_the_paper():
    assert {path.stem for path in (CONFIGS / "ablations").glob("*.json")} == set(ABLATIONS)


def test_soccermix_models_location_and_direction_only():
    model = build_model(load_config(CONFIGS / "soccermix.json")["model"])
    assert isinstance(model, HierarchicalMixture)
    assert set(model.groups.values()) == {"direction"}
    assert len(model.groups) == 21
    assert not model.receival_split
