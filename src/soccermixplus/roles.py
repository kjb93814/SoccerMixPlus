import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

ROLES = tuple(
    (position, side)
    for position, sides in (
        ("Goalkeeper", ("Centre",)),
        ("Defender", ("Left", "Left/Centre", "Centre", "Centre/Right", "Right")),
        ("Wing Back", ("Left", "Right")),
        ("Defensive Midfielder", ("Left/Centre", "Centre", "Centre/Right")),
        ("Midfielder", ("Left", "Left/Centre", "Centre", "Centre/Right", "Right")),
        ("Attacking Midfielder", ("Left", "Left/Centre", "Centre", "Centre/Right", "Right")),
        ("Striker", ("Left/Centre", "Centre", "Centre/Right")),
    )
    for side in sides
)
ROLE_IDS = {role: i for i, role in enumerate(ROLES)}
STRIKER_SIDES = {"Left": "Left/Centre", "Right": "Centre/Right"}

BROAD_POSITIONS = {
    "Goalkeeper": "Goalkeeper",
    "Defender": "Defender",
    "Wing Back": "Defender",
    "Defensive Midfielder": "Midfielder",
    "Midfielder": "Midfielder",
    "Attacking Midfielder": "Midfielder",
    "Striker": "Forward",
}

FORMATIONS = {
    2: "442",
    3: "41212",
    4: "433",
    5: "451",
    6: "4411",
    7: "4141",
    8: "4231",
    9: "4321",
    10: "532",
    11: "541",
    12: "352",
    13: "343",
    15: "4222",
    16: "3511",
    17: "3421",
    18: "3412",
    19: "3142",
    20: "343d",
    21: "4132",
    22: "4240",
    23: "4312",
    24: "3241",
    25: "3331",
}
DIAGRAM_SLOTS = {
    3: {
        1: ("Goalkeeper", "Centre"),
        2: ("Defender", "Right"),
        3: ("Defender", "Left"),
        4: ("Defensive Midfielder", "Centre"),
        5: ("Defender", "Centre/Right"),
        6: ("Defender", "Left/Centre"),
        7: ("Midfielder", "Right"),
        8: ("Attacking Midfielder", "Centre"),
        9: ("Striker", "Left/Centre"),
        10: ("Striker", "Centre/Right"),
        11: ("Midfielder", "Left"),
    },
    23: {
        1: ("Goalkeeper", "Centre"),
        2: ("Defender", "Right"),
        3: ("Defender", "Left"),
        4: ("Midfielder", "Centre"),
        5: ("Defender", "Centre/Right"),
        6: ("Defender", "Left/Centre"),
        7: ("Midfielder", "Right"),
        8: ("Attacking Midfielder", "Centre"),
        9: ("Striker", "Centre/Right"),
        10: ("Striker", "Left/Centre"),
        11: ("Midfielder", "Left"),
    },
}

EVENT_TYPES = {18: "off", 19: "on", 20: "off", 34: "line_up", 40: "formation"}
EVENT_ORDER = {"off": 0, "on": 1, "formation": 2}
NOMINAL_STARTS = {1: 0, 2: 45, 3: 90, 4: 105}

Q_PLAYERS, Q_BROAD_POSITION, Q_FORMATION, Q_SLOTS, Q_SLOT, Q_POSITION, Q_SIDE = 30, 44, 130, 131, 145, 292, 293

DECLARED_SIDES = {
    1: "Left",
    2: "Right",
    3: "Centre",
    4: "Left/Centre",
    5: "Centre/Right",
    6: "Left/Centre/Right",
    7: "Left/Right",
}
STRIKER = 9
DECLARED_POSITIONS = {
    1: ("Goalkeeper",),
    2: ("Wing Back",),
    3: ("Defender", "Wing Back"),
    4: ("Defender",),
    5: ("Defensive Midfielder",),
    6: ("Attacking Midfielder",),
    7: ("Midfielder", "Defensive Midfielder", "Attacking Midfielder"),
    STRIKER: ("Striker",),
}
FLEXIBLE_POSITIONS = {
    8: ("Midfielder", "Attacking Midfielder", "Striker"),
    10: ("Striker", "Attacking Midfielder"),
}

SEGMENT_COLUMNS = ["game_id", "team_id", "player_id", "role", "start", "end"]
TIME_TOLERANCE = 1e-7


@dataclass
class RoleView:
    segments: pd.DataFrame
    action_roles: np.ndarray


@dataclass
class SeasonRoles:
    mixture: RoleView
    matching: RoleView
    match_minutes: pd.Series


def reconstruct_roles(seasons):
    feeds = [read_matches(season) for season in seasons]
    slots = learn_slots(match for feed in feeds for match in feed)
    return [build_season(season, feed, slots) for season, feed in zip(seasons, feeds)]


# Provider feeds
class Clock:
    def __init__(self, periods):
        self.starts, self.end = {}, 0.0
        for period in sorted(periods, key=lambda period: period["id"]):
            self.starts[period["id"]] = self.end
            self.end += 60.0 * period["lengthMin"] + period["lengthSec"]

    def seconds(self, period, minute, second):
        return self.starts[period] + max(0.0, 60.0 * (minute - NOMINAL_STARTS[period]) + second)


@dataclass
class Match:
    game_id: str
    clock: Clock
    line_ups: list
    cards: list
    events: list


def read_matches(season):
    events = {}
    for match in read_feed(season.directory / "ma3.json"):
        relevant = [event for event in match["liveData"]["event"] if event["typeId"] in EVENT_TYPES]
        events[match["matchInfo"]["id"]] = relevant

    games, matches = set(season.games["game_id"]), []
    for match in read_feed(season.directory / "ma1_detailed.json"):
        game_id, live = match["matchInfo"]["id"], match["liveData"]
        if game_id in games:
            clock = Clock(live["matchDetails"]["period"])
            matches.append(Match(game_id, clock, live["lineUp"], live.get("card", []), events[game_id]))
    return matches


def read_feed(path):
    feed = json.loads(path.read_bytes())
    matches = feed["match"] if isinstance(feed, dict) else feed
    return [match for match in matches if "matchInfo" in match]


def qualifiers(event):
    return {item["qualifierId"]: item.get("value") for item in event["qualifier"]}


# Formation slots
def role_id(position, side):
    return ROLE_IDS[position, STRIKER_SIDES.get(side, side) if position == "Striker" else side]


def starting_roles(line_up):
    starters = [player for player in line_up["player"] if player["position"] != "Substitute"]
    return [
        (player["playerId"], int(player["formationPlace"]), role_id(player["position"], player["positionSide"]))
        for player in starters
    ]


def learn_slots(matches):
    observed = {}
    for match in matches:
        for line_up in match.line_ups:
            for _, slot, role in starting_roles(line_up):
                if observed.setdefault((line_up["formationUsed"], slot), role) != role:
                    raise ValueError(f"Inconsistent role for slot {slot} of formation {line_up['formationUsed']}")
    slots = {
        (formation, slot): observed[name, slot]
        for formation, name in FORMATIONS.items()
        for slot in range(1, 12)
        if (name, slot) in observed
    }
    for formation, diagram in DIAGRAM_SLOTS.items():
        slots.update({(formation, slot): ROLE_IDS[role] for slot, role in diagram.items()})
    return slots


def confirms_slot(details, role):
    position, side = ROLES[role]
    declared = int(details.get(Q_POSITION) or 0)
    declared_side = DECLARED_SIDES.get(int(details.get(Q_SIDE) or 0))
    if declared_side:
        if declared == STRIKER:
            declared_side = STRIKER_SIDES.get(declared_side, declared_side)
        overlap = set(declared_side.split("/")) & set(side.split("/"))
        if declared in DECLARED_POSITIONS:
            return bool(position in DECLARED_POSITIONS[declared] and overlap)
        if position in FLEXIBLE_POSITIONS.get(declared, ()) and overlap:
            return True
    return details.get(Q_BROAD_POSITION) == BROAD_POSITIONS[position]


# Role timelines
class Timeline:
    def __init__(self):
        self.active, self.segments = {}, []

    def assign(self, player, role, time):
        self.release(player, time)
        if role is not None:
            self.active[player] = (role, time)

    def release(self, player, time):
        role, start = self.active.pop(player, (None, time))
        if time > start:
            self.segments.append((player, role, start, time))

    def clear(self, time):
        for player in list(self.active):
            self.release(player, time)


def state_changes(match, team):
    changes = []
    for event in match.events:
        kind = EVENT_TYPES[event["typeId"]]
        if event["contestantId"] == team and kind != "line_up":
            time = match.clock.seconds(event["periodId"], event["timeMin"], event["timeSec"])
            changes.append((time, EVENT_ORDER[kind], event["eventId"], kind, event))
    for card in match.cards:
        if card.get("contestantId") == team and card["type"] in ("RC", "Y2C") and card.get("playerId"):
            minute, second = map(int, card["timeMinSec"].split(":"))
            time = match.clock.seconds(card["periodId"], minute, second)
            changes.append((time, EVENT_ORDER["off"], -1, "off", card))
    changes.sort(key=lambda change: change[:3])
    return [(time, kind, event) for time, _, _, kind, event in changes]


def initial_formation(match, line_up):
    for event in match.events:
        if EVENT_TYPES[event["typeId"]] == "line_up" and event["contestantId"] == line_up["contestantId"]:
            return int(qualifiers(event)[Q_FORMATION])
    return next(formation for formation, name in FORMATIONS.items() if name == line_up["formationUsed"])


def team_timelines(match, line_up, slots):
    mixture, matching = Timeline(), Timeline()
    formation = initial_formation(match, line_up)
    for player, _, role in starting_roles(line_up):
        mixture.assign(player, role, 0.0)
        matching.assign(player, role, 0.0)

    for time, kind, event in state_changes(match, line_up["contestantId"]):
        if kind == "off":
            mixture.release(event["playerId"], time)
            matching.release(event["playerId"], time)
        elif kind == "on":
            details = qualifiers(event)
            role = slots[formation, int(details[Q_SLOT])]
            mixture.assign(event["playerId"], role, time)
            matching.assign(event["playerId"], role if confirms_slot(details, role) else None, time)
        else:
            details = qualifiers(event)
            formation = int(details[Q_FORMATION])
            players = [player.strip() for player in details[Q_PLAYERS].split(",")]
            places = [int(place) for place in details[Q_SLOTS].split(",")]
            for timeline in (mixture, matching):
                timeline.clear(time)
                for player, place in zip(players, places):
                    if place > 0:
                        timeline.assign(player, slots[formation, place], time)

    mixture.clear(match.clock.end)
    matching.clear(match.clock.end)
    return mixture.segments, matching.segments


def build_season(season, matches, slots):
    views = [], []
    for match in matches:
        for line_up in match.line_ups:
            for rows, segments in zip(views, team_timelines(match, line_up, slots)):
                rows += [(match.game_id, line_up["contestantId"], *segment) for segment in segments]

    starts = {(match.game_id, period): start for match in matches for period, start in match.clock.starts.items()}
    mixture, matching = (build_view(season.actions, rows, starts) for rows in views)
    minutes = pd.Series({match.game_id: match.clock.end / 60.0 for match in matches})
    return SeasonRoles(mixture, matching, minutes)


def build_view(actions, rows, period_starts):
    segments = pd.DataFrame(rows, columns=SEGMENT_COLUMNS)
    segments["seconds"] = segments["end"] - segments["start"]

    keys = ["game_id", "team_id", "player_id"]
    periods = pd.MultiIndex.from_frame(actions[["game_id", "period_id"]])
    times = actions[keys].assign(
        row=np.arange(len(actions)),
        time=pd.Series(period_starts).reindex(periods).to_numpy() + actions["time_seconds"].to_numpy(float),
    )
    located = pd.merge_asof(
        times.sort_values("time", kind="stable"),
        segments.sort_values("start", kind="stable"),
        left_on="time",
        right_on="start",
        by=keys,
    )
    located = located[located["time"] < located["end"] + TIME_TOLERANCE]
    action_roles = np.full(len(actions), -1)
    action_roles[located["row"]] = located["role"].astype(int)
    return RoleView(segments, action_roles)
