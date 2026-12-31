import numpy as np
import pandas as pd
from scipy import sparse


class ActionEmbeddings:
    def __init__(self, values):
        self.values = sparse.csr_matrix(values)

    def aggregate(self, groups, minutes):
        rows = np.flatnonzero(groups >= 0)
        shape = (len(minutes), len(groups))
        selection = sparse.csr_matrix((np.ones(len(rows)), (groups[rows], rows)), shape=shape)
        return (selection @ self.values).toarray()


class StyleVectors:
    def __init__(self, season, roles, embeddings):
        self.season = season
        self.roles = roles
        self.embeddings = embeddings

    def aggregate(self, minutes, **keys):
        actions = self.season.actions.assign(**keys)
        columns = list(minutes.index.names)
        index = pd.Index(actions[columns[0]]) if len(columns) == 1 else pd.MultiIndex.from_frame(actions[columns])
        return self.embeddings.aggregate(minutes.index.get_indexer(index), minutes.to_numpy(float))

    def players(self, players):
        minutes = self.season.minutes_played().groupby("player_id")["minutes_played"].sum()
        return self.aggregate(minutes.reindex(pd.Index(players, name="player_id")))

    def teams(self, teams):
        matches = self.season.team_matches()
        minutes = matches["game_id"].map(self.roles.match_minutes).groupby(matches["team_id"]).sum()
        return self.aggregate(minutes.reindex(pd.Index(teams, name="team_id")))


def l1_normalize(vectors):
    vectors = np.asarray(vectors, dtype=float)
    mass = np.abs(vectors).sum(axis=-1, keepdims=True)
    return np.divide(vectors, mass, out=np.zeros_like(vectors), where=mass > 0)
