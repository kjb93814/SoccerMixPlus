import argparse
import json
import warnings
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd

from soccermixplus.roles import BROAD_POSITIONS, DECLARED_SIDES, FORMATIONS

from socceraction.atomic.spadl.config import actiontypes, actiontypes_df

TEAMS, SUBSTITUTES, TRANSFERS = 4, 3, 4
LINES = {
    "Goalkeeper": 8,
    "Defender": 28,
    "Wing Back": 40,
    "Defensive Midfielder": 42,
    "Midfielder": 52,
    "Attacking Midfielder": 70,
    "Striker": 82,
}
CHANNELS = {"Left": 58, "Left/Centre": 44, "Centre": 34, "Centre/Right": 24, "Right": 10}
SHAPES = {
    "442": "Goalkeeper:Centre Defender:Right Defender:Left Midfielder:Left/Centre Defender:Centre/Right "
    "Defender:Left/Centre Midfielder:Right Midfielder:Centre/Right Striker:Left/Centre Striker:Centre/Right "
    "Midfielder:Left",
    "433": "Goalkeeper:Centre Defender:Right Defender:Left Defensive_Midfielder:Centre Defender:Centre/Right "
    "Defender:Left/Centre Midfielder:Centre/Right Midfielder:Left/Centre Striker:Centre Attacking_Midfielder:Right "
    "Attacking_Midfielder:Left",
    "352": "Goalkeeper:Centre Wing_Back:Right Wing_Back:Left Defender:Left/Centre Defender:Centre "
    "Defender:Centre/Right Midfielder:Centre/Right Midfielder:Centre Striker:Left/Centre Striker:Centre/Right "
    "Midfielder:Left/Centre",
}
SHAPES = {name: [tuple(slot.replace("_", " ").split(":")) for slot in shape.split()] for name, shape in SHAPES.items()}
FORMATION_IDS = {name: number for number, name in FORMATIONS.items()}
SIDE_IDS = {side: number for number, side in DECLARED_SIDES.items()}
POSITION_IDS = {
    "Goalkeeper": 1,
    "Wing Back": 2,
    "Defender": 4,
    "Defensive Midfielder": 5,
    "Attacking Midfielder": 6,
    "Midfielder": 7,
    "Striker": 9,
}
CHOICES = ("pass", "dribble", "take_on", "cross", "shot", "clearance", "bad_touch")
PITCH = np.array([105.0, 68.0])
GOAL, CENTRE = np.array([105.0, 34.0]), PITCH / 2


# Squads
def make_players(rng):
    count = TEAMS * (11 + SUBSTITUTES)
    return pd.DataFrame(
        {
            "player_id": [f"p{i:03d}" for i in range(count)],
            "player_name": [f"Player {i:03d}" for i in range(count)],
            "offset": list(rng.normal(0.0, (9.0, 5.0), (count, 2))),
            "choices": list(rng.dirichlet((9.0, 6.0, 1.2, 1.2, 1.2, 0.8, 0.6), count)),
            "heading": rng.uniform(-1.0, 1.0, count),
        }
    ).set_index("player_id")


def make_squads(players):
    return {f"t{i}": squad.tolist() for i, squad in enumerate(np.array_split(players.index.to_numpy(), TEAMS))}


def transfer(squads, rng):
    squads = {team: list(squad) for team, squad in squads.items()}
    for slot in rng.choice(np.arange(1, 11), TRANSFERS, replace=False):
        first, second = rng.choice(list(squads), 2, replace=False)
        squads[first][slot], squads[second][slot] = squads[second][slot], squads[first][slot]
    return squads


# Matches
class Side:
    def __init__(self, team, squad, formation):
        self.team, self.formation, self.shape = team, formation, formation
        self.slots = dict(enumerate(squad[:11], start=1))
        self.starters, self.bench = dict(self.slots), list(squad[11:])
        self.minutes = {player: [0, None] for player in self.starters.values()}

    def role(self, player):
        slot = next(slot for slot, member in self.slots.items() if member == player)
        return SHAPES[self.shape][slot - 1]


class Game:
    def __init__(self, game_id, sides, players, rng):
        self.game_id, self.sides, self.players, self.rng = game_id, sides, players, rng
        self.rows, self.events, self.cards = [], [], []
        self.periods = [int(length) for length in rng.randint(2700, 3000, 2)]
        self.changes = sorted(self.plan_changes(), key=lambda change: change[0])

    def plan_changes(self):
        for side in range(2):
            times = np.sort(self.rng.choice(np.arange(60, 2400), SUBSTITUTES, replace=False))
            for time, slot in zip(times, self.rng.choice(np.arange(2, 12), SUBSTITUTES, replace=False)):
                yield int(time), side, "substitution", int(slot)
            if self.rng.random_sample() < 0.4:
                yield int(self.rng.randint(60, 2400)), side, "formation", None
            if self.rng.random_sample() < 0.1:
                yield int(self.rng.randint(1800, 2400)), side, "red_card", int(self.rng.randint(2, 12))

    def log(self, side, kind, time, player=None, **qualifiers):
        event = {
            "id": len(self.events) + 1,
            "eventId": len(self.events) + 1,
            "typeId": kind,
            "periodId": 16 if time is None else 2,
            "timeMin": 0 if time is None else 45 + time // 60,
            "timeSec": 0 if time is None else time % 60,
            "contestantId": side.team,
            "qualifier": [{"qualifierId": int(key[1:]), "value": str(value)} for key, value in qualifiers.items()],
        }
        self.events.append(event if player is None else {**event, "playerId": player})

    def line_up(self, side):
        slots = {"q30": ", ".join(side.slots.values()), "q131": ", ".join(map(str, side.slots))}
        return {"q130": FORMATION_IDS[side.shape], **slots}

    def apply(self, time, index, kind, slot):
        side = self.sides[index]
        minute = 45 + time // 60
        if kind == "formation":
            side.shape = self.rng.choice([shape for shape in SHAPES if shape != side.shape])
            self.log(side, 40, time, **self.line_up(side))
        elif slot in side.slots:
            leaving = side.slots.pop(slot)
            side.minutes[leaving][1] = minute
            if kind == "red_card":
                card = {"contestantId": side.team, "periodId": 2, "timeMin": minute, "type": "RC", "playerId": leaving}
                self.cards.append({**card, "timeMinSec": f"{minute}:{time % 60:02d}"})
                return
            entering = side.bench.pop(0)
            side.slots[slot] = entering
            side.minutes[entering] = [minute, None]
            position, channel = side.role(entering)
            declared = position if self.rng.random_sample() < 0.9 else "Goalkeeper"
            self.log(side, 18, time, leaving)
            self.log(side, 19, time, entering, q145=slot, q44=BROAD_POSITIONS[declared],
                     q292=POSITION_IDS[declared], q293=SIDE_IDS[channel])

    def simulate(self):
        for side in self.sides:
            self.log(side, 34, None, **self.line_up(side))
        for period, length in enumerate(self.periods, start=1):
            self.period, self.time = period, 0.0
            pending = list(self.changes) if period == 2 else []
            self.kick_off(period - 1)
            while self.time < length - 30:
                while pending and pending[0][0] <= self.time:
                    self.apply(*pending.pop(0))
                    if self.holder not in self.sides[self.index].slots.values():
                        self.holder = self.pick(self.index)
                self.step()
        return self

    def pick(self, index):
        return self.rng.choice(list(self.sides[index].slots.values()))

    def home_position(self, index, player):
        position, channel = self.sides[index].role(player)
        base = np.array([LINES[position], CHANNELS[channel]], dtype=float)
        return self.clip(base + self.players.at[player, "offset"] + self.rng.normal(0.0, 7.0, 2))

    def clip(self, point):
        return np.clip(point, 0.5, PITCH - 0.5)

    def act(self, action, index, player, start, end=None):
        end = start if end is None else end
        if index == 1:
            start, end = PITCH - start, PITCH - end
        self.rows.append((self.period, self.time, self.sides[index].team, player, *start, *(end - start), action))

    def give(self, index, player, point):
        self.index, self.holder, self.point = index, player, point

    def kick_off(self, index):
        self.give(index, self.pick(index), CENTRE)
        self.distribute("pass")

    def turnover(self, action, point):
        player = self.pick(1 - self.index)
        self.act(action, 1 - self.index, player, PITCH - point)
        self.give(1 - self.index, player, PITCH - point)

    def distribute(self, action, target=None):
        self.time += self.rng.gamma(2.0, 3.0)
        mates = [player for player in self.sides[self.index].slots.values() if player != self.holder]
        homes = np.array([self.home_position(self.index, player) for player in mates])
        angles = np.arctan2(*(homes - self.point).T[::-1])
        fit = np.exp(1.5 * np.cos(angles - self.players.at[self.holder, "heading"]))
        receiver = self.rng.choice(len(mates), p=fit / fit.sum())
        target = homes[receiver] if target is None else target
        self.act(action, self.index, self.holder, self.point, target)
        self.time += self.rng.gamma(2.0, 1.5)
        outcome = self.rng.random_sample()
        if outcome < 0.80:
            self.act("receival", self.index, mates[receiver], target)
            self.give(self.index, mates[receiver], target)
        elif outcome < 0.93:
            self.turnover("interception", target)
        elif outcome < 0.94:
            self.act("offside", self.index, mates[receiver], target)
            self.give(1 - self.index, self.pick(1 - self.index), PITCH - target)
            self.distribute("freekick")
        else:
            edge = np.array([target[0], 0.0 if target[1] < 34 else 68.0])
            self.act("out", self.index, self.holder, edge)
            self.give(1 - self.index, self.pick(1 - self.index), PITCH - edge)
            self.distribute("throw_in")

    def step(self):
        x = self.point[0]
        allowed = np.array([1, 1, 1, x > 65, x > 72, x < 35, 1], dtype=float)
        weights = self.players.at[self.holder, "choices"] * allowed
        action = self.rng.choice(CHOICES, p=weights / weights.sum())
        if action in ("pass", "cross"):
            self.distribute(action, self.clip(self.rng.normal((95.0, 34.0), 5.0)) if action == "cross" else None)
            return

        self.time += self.rng.gamma(2.0, 3.0)
        if action == "dribble":
            heading = self.players.at[self.holder, "heading"] + self.rng.normal(0.0, 0.8)
            end = self.clip(self.point + self.rng.gamma(3.0, 2.5) * np.array([np.cos(heading), np.sin(heading)]))
            self.act(action, self.index, self.holder, self.point, end)
            self.point = end
        elif action == "clearance":
            end = self.clip(self.point + self.rng.normal((35.0, 0.0), 10.0))
            self.act(action, self.index, self.holder, self.point, end)
            self.turnover("interception", end)
        elif action == "shot":
            self.shoot(action, self.point, 0.12)
        else:
            self.act(action, self.index, self.holder, self.point)
            if action == "bad_touch" or self.rng.random_sample() < 0.3:
                self.turnover("tackle", self.point)
            elif self.rng.random_sample() < 0.3:
                self.act("foul", 1 - self.index, self.pick(1 - self.index), PITCH - self.point)
                if np.abs(self.point - (97.0, 34.0)).max() < 20:
                    self.shoot("shot_penalty", np.array([94.0, 34.0]), 0.75)
                else:
                    self.distribute("freekick")

    def shoot(self, action, point, success):
        self.act(action, self.index, self.holder, point, GOAL + (0.0, self.rng.normal(0.0, 3.0)))
        outcome = self.rng.random_sample()
        keeper = self.sides[1 - self.index].slots[1]
        if outcome < success:
            if self.rng.random_sample() < 0.05:
                self.act("owngoal", 1 - self.index, self.pick(1 - self.index), PITCH - GOAL)
            else:
                self.act("goal", self.index, self.holder, GOAL)
            self.kick_off(1 - self.index)
        elif outcome < success + 0.3:
            self.act("keeper_save", 1 - self.index, keeper, np.array([4.0, 34.0]))
            self.give(1 - self.index, keeper, np.array([4.0, 34.0]))
        elif outcome < success + 0.4:
            self.act("out", self.index, self.holder, GOAL)
            self.give(self.index, self.pick(self.index), np.array([104.5, self.rng.choice([0.5, 67.5])]))
            self.distribute("corner", self.clip(self.rng.normal((97.0, 34.0), 5.0)))
        else:
            self.act("out", self.index, self.holder, GOAL)
            self.give(1 - self.index, keeper, np.array([5.0, 34.0]))
            self.distribute("goalkick")

    # Tables and feeds
    def actions(self):
        columns = ["period_id", "time_seconds", "team_id", "player_id", "x", "y", "dx", "dy", "type_name"]
        actions = pd.DataFrame(self.rows, columns=columns)
        actions["type_id"] = actions.pop("type_name").map(actiontypes.index)
        return actions.assign(game_id=self.game_id, action_id=np.arange(len(actions)), bodypart_id=0)

    def appearances(self):
        first, second = (length // 60 + 1 for length in self.periods)
        for side in self.sides:
            for player, (start, end) in side.minutes.items():
                minutes = (first if start == 0 else 0) + (45 + second if end is None else end) - max(start, 45)
                yield player, self.game_id, side.team, minutes

    def ma1(self):
        line_ups = []
        for side in self.sides:
            players = [
                {"playerId": player, "position": position, "positionSide": channel, "formationPlace": str(slot)}
                for (slot, player), (position, channel) in zip(side.starters.items(), SHAPES[side.formation])
            ]
            entered = [player for player in side.minutes if player not in side.starters.values()]
            players += [{"playerId": player, "position": "Substitute"} for player in entered]
            line_ups.append({"contestantId": side.team, "formationUsed": side.formation, "player": players})
        periods = [{"id": i, "lengthMin": s // 60, "lengthSec": s % 60} for i, s in enumerate(self.periods, start=1)]
        live = {"matchDetails": {"period": periods}, "card": self.cards, "lineUp": line_ups}
        return {"matchInfo": {"id": self.game_id}, "liveData": live}

    def ma3(self):
        return {"matchInfo": {"id": self.game_id}, "liveData": {"event": self.events}}


# Seasons
def write_season(directory, squads, players, rng):
    directory.mkdir(parents=True, exist_ok=True)
    formations = dict(zip(squads, rng.permutation(np.resize(list(SHAPES), TEAMS))))
    games = []
    for number, teams in enumerate(permutations(squads, 2)):
        sides = [Side(team, squads[team], formations[team]) for team in teams]
        games.append(Game(f"g{number:02d}", sides, players, rng).simulate())

    fixtures = pd.DataFrame(
        {
            "game_id": [game.game_id for game in games],
            "game_day": np.arange(len(games)) + 1,
            "game_date": pd.date_range("2000-01-01", periods=len(games), freq="7D"),
            "home_team_id": [game.sides[0].team for game in games],
            "away_team_id": [game.sides[1].team for game in games],
        }
    )
    columns = ["player_id", "game_id", "team_id", "minutes_played"]
    appearances = pd.DataFrame([row for game in games for row in game.appearances()], columns=columns)
    tables = {
        "atomic_actiontypes": actiontypes_df(),
        "games": fixtures,
        "teams": pd.DataFrame({"team_id": list(squads), "team_name": [f"Team {team[1:]}" for team in squads]}),
        "players": players["player_name"].reset_index(),
        "player_games": appearances,
        **{f"atomic_actions/game_{game.game_id}": game.actions() for game in games},
    }
    with warnings.catch_warnings(), pd.HDFStore(directory / "atomic_spadl.h5", mode="w") as store:
        warnings.filterwarnings("ignore", message="serializing objects with pickle")
        for name, table in tables.items():
            store.put(name, table, format="table")
    feeds = {"ma1_detailed": {"match": [game.ma1() for game in games]}, "ma3": [game.ma3() for game in games]}
    for name, feed in feeds.items():
        (directory / f"{name}.json").write_text(json.dumps(feed), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="Write two seasons of randomly generated matches.")
    parser.add_argument("--output", default="data/example")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rng = np.random.RandomState(args.seed)
    players = make_players(rng)
    squads = make_squads(players)
    for season, members in (("train", squads), ("test", transfer(squads, rng))):
        write_season(Path(args.output) / season, members, players, rng)


if __name__ == "__main__":
    main()
