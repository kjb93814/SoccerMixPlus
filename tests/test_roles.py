import numpy as np
import pandas as pd
import pytest

from soccermixplus.roles import (
    ROLE_IDS,
    ROLES,
    Clock,
    Match,
    build_view,
    confirms_slot,
    learn_slots,
    team_timelines,
)

RIGHT_BACK = ROLE_IDS["Defender", "Right"]
LEFT_MIDFIELDER = ROLE_IDS["Midfielder", "Left"]
STRIKER = ROLE_IDS["Striker", "Centre"]
CENTRAL_MIDFIELDER = ROLE_IDS["Midfielder", "Centre"]
CLOCK = Clock([{"id": 1, "lengthMin": 45, "lengthSec": 30}, {"id": 2, "lengthMin": 50, "lengthSec": 0}])
SECOND_HALF = 45 * 60 + 30


def line_up(formation, *starters):
    players = [
        {"playerId": player, "position": position, "positionSide": side, "formationPlace": str(slot)}
        for player, position, side, slot in starters
    ]
    players.append({"playerId": "sub", "position": "Substitute"})
    return {"contestantId": "team", "formationUsed": formation, "player": players}


FLAT = line_up("442", ("a", "Defender", "Right", 2), ("b", "Midfielder", "Left", 11))
DIAMOND = line_up("433", ("a", "Midfielder", "Centre", 2), ("b", "Striker", "Centre", 11))
SLOTS = learn_slots([Match("g", CLOCK, [FLAT, DIAMOND], [], [])])


def event(kind, minute, player=None, second=0, number=1, **details):
    qualifier = [{"qualifierId": int(key[1:]), "value": str(value)} for key, value in details.items()]
    return {
        "typeId": kind,
        "periodId": 2,
        "timeMin": minute,
        "timeSec": second,
        "eventId": number,
        "contestantId": "team",
        "playerId": player,
        "qualifier": qualifier,
    }


def timelines(events=(), cards=()):
    return team_timelines(Match("g", CLOCK, [FLAT], list(cards), list(events)), FLAT, SLOTS)


def test_clock_uses_actual_period_lengths():
    assert CLOCK.seconds(1, 10, 5) == 605
    assert CLOCK.seconds(2, 45, 0) == SECOND_HALF
    assert CLOCK.seconds(2, 60, 30) == SECOND_HALF + 930
    assert CLOCK.end == SECOND_HALF + 3000


def test_roles_are_complete():
    assert len(ROLES) == 24
    assert SLOTS[2, 2] == RIGHT_BACK
    assert SLOTS[4, 2] == CENTRAL_MIDFIELDER


def test_substitute_takes_the_slot_of_the_replaced_player():
    events = [event(18, 60, "a"), event(19, 60, "sub", number=2, q145=2, q44="Defender", q292=3, q293=2)]
    expected = [
        ("a", RIGHT_BACK, 0.0, SECOND_HALF + 900),
        ("b", LEFT_MIDFIELDER, 0.0, CLOCK.end),
        ("sub", RIGHT_BACK, SECOND_HALF + 900, CLOCK.end),
    ]
    assert [sorted(view) for view in timelines(events)] == [expected, expected]


def test_contradicting_substitution_is_left_out_of_role_matching():
    events = [event(18, 60, "a"), event(19, 60, "sub", number=2, q145=2, q44="Midfielder", q292=7, q293=3)]
    mixture, matching = timelines(events)
    assert ("sub", RIGHT_BACK, SECOND_HALF + 900, CLOCK.end) in mixture
    assert sorted(player for player, *_ in matching) == ["a", "b"]


def test_formation_change_reassigns_every_active_player():
    mixture, matching = timelines([event(40, 70, q130=4, q30="a, b, sub", q131="2, 11, 0")])
    change = SECOND_HALF + 1500
    assert sorted(mixture) == [
        ("a", RIGHT_BACK, 0.0, change),
        ("a", CENTRAL_MIDFIELDER, change, CLOCK.end),
        ("b", LEFT_MIDFIELDER, 0.0, change),
        ("b", STRIKER, change, CLOCK.end),
    ]
    assert matching == mixture


@pytest.mark.parametrize(("kind", "end"), [("RC", SECOND_HALF + 615), ("Y2C", SECOND_HALF + 615), ("YC", CLOCK.end)])
def test_only_dismissals_end_a_role(kind, end):
    card = {"contestantId": "team", "periodId": 2, "timeMinSec": "55:15", "type": kind, "playerId": "a"}
    assert ("a", RIGHT_BACK, 0.0, end) in timelines(cards=[card])[0]


@pytest.mark.parametrize(
    ("details", "role", "confirmed"),
    [
        ({292: "3", 293: "2"}, ("Defender", "Right"), True),
        ({292: "3", 293: "1"}, ("Defender", "Right"), False),
        ({292: "8", 293: "1"}, ("Midfielder", "Left"), True),
        ({292: "9", 293: "1"}, ("Striker", "Left/Centre"), True),
        ({292: "10", 293: "3", 44: "Forward"}, ("Midfielder", "Centre"), False),
        ({44: "Midfielder"}, ("Attacking Midfielder", "Centre"), True),
        ({44: "Forward"}, ("Defender", "Centre"), False),
        ({}, ("Defender", "Centre"), False),
    ],
)
def test_declared_position_must_agree_with_the_slot(details, role, confirmed):
    assert confirms_slot(details, ROLE_IDS[role]) == confirmed


def test_inconsistent_slots_are_rejected():
    other = line_up("442", ("a", "Defender", "Left", 2))
    with pytest.raises(ValueError):
        learn_slots([Match("g", CLOCK, [FLAT, other], [], [])])


def test_actions_receive_the_role_active_at_their_time():
    actions = pd.DataFrame(
        {
            "game_id": "g",
            "team_id": "team",
            "player_id": ["a", "a", "a", "x"],
            "period_id": [1, 2, 2, 1],
            "time_seconds": [0.0, 899.0, 901.0, 10.0],
        }
    )
    change = SECOND_HALF + 900.0
    rows = [("g", "team", "a", RIGHT_BACK, 0.0, change), ("g", "team", "sub", RIGHT_BACK, change, CLOCK.end)]
    view = build_view(actions, rows, {("g", 1): 0.0, ("g", 2): float(SECOND_HALF)})
    np.testing.assert_array_equal(view.action_roles, [RIGHT_BACK, RIGHT_BACK, -1, -1])
