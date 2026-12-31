import numpy as np
from threadpoolctl import threadpool_limits

from src.ext.playervectors_main.playervectors.playervectors_nmf import PlayerVectorsNMF


class PlayerVectors:
    def __init__(
        self,
        components,
        end_location_actions=("pass",),
        grid=(50, 50),
        sigma=3.0,
        max_iter=1000,
        min_minutes=900,
        seed=814,
    ):
        self.min_minutes = min_minutes
        self.vectorizer = PlayerVectorsNMF(
            grid=tuple(grid),
            sigma=sigma,
            actions=tuple(components),
            components=tuple(components.values()),
            use_end_location_actions=set(end_location_actions),
            nmf_max_iter=max_iter,
            nmf_random_state=seed,
        )

    def fit(self, season):
        minutes = season.minutes_played().groupby("player_id")["minutes_played"].sum()
        with threadpool_limits(limits=1):
            self.vectorizer.fit(heatmap_events(season.actions), minutes.to_dict(), min_minutes=self.min_minutes)
        return self

    def embed(self, season):
        return HeatmapEmbeddings(self.vectorizer, heatmap_events(season.actions))


class HeatmapEmbeddings:
    def __init__(self, vectorizer, events):
        self.vectorizer = vectorizer
        self.events = events

    def aggregate(self, groups, minutes):
        names = [str(group) for group in range(len(minutes))]
        events = self.events.assign(player_id=groups.astype(str))
        with threadpool_limits(limits=1):
            vectors = self.vectorizer.transform(events, dict(zip(names, minutes)))
        return np.stack([vectors[name] for name in names])


def heatmap_events(actions):
    events = actions[["player_id", "type_name"]].copy()
    for axis in ("x", "y"):
        events[f"start_{axis}"] = actions[axis]
        events[f"end_{axis}"] = actions[axis] + actions[f"d{axis}"]
    return events
