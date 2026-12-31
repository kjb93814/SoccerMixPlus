import pickle

from .mixture import HierarchicalMixture
from .player_vectors import PlayerVectors
from .vaep import AtomicVAEP

MODELS = {
    "hierarchical_mixture": HierarchicalMixture,
    "player_vectors": PlayerVectors,
    "atomic_vaep": AtomicVAEP,
}


def build_model(config):
    config = dict(config)
    return MODELS[config.pop("type")](**config)


def save_model(model, path):
    with open(path, "wb") as file:
        pickle.dump(model, file)


def load_model(path):
    with open(path, "rb") as file:
        return pickle.load(file)
