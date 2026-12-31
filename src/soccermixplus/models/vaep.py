import os
import warnings

import numpy as np
import pandas as pd
import socceraction.atomic.spadl as atomicspadl
import socceraction.atomic.vaep.features as fs
import socceraction.atomic.vaep.formula as formula
import socceraction.atomic.vaep.labels as lab

from ..style import ActionEmbeddings

FEATURES = (
    fs.actiontype_onehot,
    fs.bodypart_onehot,
    fs.goalscore,
    fs.location,
    fs.polar,
    fs.movement_polar,
    fs.direction,
    fs.team,
    fs.time,
    fs.time_delta,
)
LABELS = {"scores": lab.scores, "concedes": lab.concedes}


class AtomicVAEP:
    def __init__(self, previous_actions=3, trees=100, max_depth=3, learning_rate=0.1, seed=814, workers=None):
        self.previous_actions = previous_actions
        self.parameters = {
            "n_estimators": trees,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
            "tree_method": "hist",
            "random_state": seed,
            "n_jobs": workers or os.cpu_count(),
        }

    def fit(self, season):
        from xgboost import XGBClassifier

        matches = self._matches(season)
        features = self._features(season, matches)
        self.classifiers = {}
        for name, label in LABELS.items():
            targets = pd.concat([label(match) for match in matches], ignore_index=True)[name]
            self.classifiers[name] = XGBClassifier(**self.parameters).fit(features, targets)
        return self

    def embed(self, season):
        matches = self._matches(season)
        features = self._features(season, matches)
        probabilities = {name: model.predict_proba(features)[:, 1] for name, model in self.classifiers.items()}
        values, start = [], 0
        for match in matches:
            rows = slice(start, start + len(match))
            scores, concedes = (pd.Series(p[rows], index=match.index) for p in probabilities.values())
            values.append(formula.value(match, scores, concedes)["vaep_value"].to_numpy())
            start += len(match)
        return ActionEmbeddings(signed_values(np.concatenate(values), season.raw_actions["type_id"].to_numpy()))

    def _matches(self, season):
        return [atomicspadl.add_names(match) for _, match in season.raw_actions.groupby("game_id", sort=False)]

    def _features(self, season, matches):
        home = season.games.set_index("game_id")["home_team_id"]
        features = []
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="DataFrameGroupBy.apply operated on the grouping columns")
            for match in matches:
                states = fs.gamestates(match, self.previous_actions)
                states = fs.play_left_to_right(states, home[match["game_id"].iloc[0]])
                features.append(pd.concat([feature(states) for feature in FEATURES], axis=1))
        return pd.concat(features, ignore_index=True).fillna(0)


def signed_values(values, types):
    embeddings = np.zeros((len(values), 2 * len(atomicspadl.actiontypes_df())))
    rows = np.arange(len(values))
    embeddings[rows, 2 * types] = np.maximum(values, 0.0)
    embeddings[rows, 2 * types + 1] = np.maximum(-values, 0.0)
    return embeddings
