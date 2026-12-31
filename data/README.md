# Data

The match event data were supplied by Opta (Stats Perform) and are not publicly distributed. They describe K League 1, the top division of professional soccer in South Korea.

| Season | Use | Matches | Actions | Action categories |
|---|---|:---:|:---:|:---:|
| 2023 | Training | 228 | 610,724 | 21 |
| 2024 | Evaluation | 227 | 612,934 | 21 |

One match of 2024 is missing because the provider could not supply its events.

![Seven actions leading to a goal](../figures/snapshot.png)

*A goal of Gangwon FC in 2024 as a sequence of atomic actions, each with a type, a time, a location, a player, and a team.*

<img src="../figures/dist_actiontypes.png" alt="Number of actions by type" width="560">

## Expected files

Every season is one directory. The commands read `data/2023` and `data/2024` unless other paths are given.

```text
data/2023/
├── atomic_spadl.h5      actions in the Atomic-SPADL format and match information
├── ma1_detailed.json    Opta MA1 Detailed feed: line-ups, cards, period lengths
└── ma3.json             Opta MA3 feed: events
```

`python scripts/make_example_data.py` writes `data/example/train` and `data/example/test`, two randomly generated seasons with the same structure.

## `atomic_spadl.h5`

The open-source library [Socceraction](https://github.com/ML-KULeuven/socceraction) converts Opta events into SPADL and Atomic-SPADL tables of this form. The paper uses the modified copy in `src/ext/socceraction`; [docs/implementation.md](../docs/implementation.md) lists the changes. All identifiers are strings.

| Key | Columns used |
|---|---|
| `atomic_actions/game_<game_id>` | `game_id`, `action_id`, `period_id`, `time_seconds`, `team_id`, `player_id`, `x`, `y`, `dx`, `dy`, `type_id`, `bodypart_id` |
| `atomic_actiontypes` | `type_id`, `type_name` |
| `games` | `game_id`, `game_day`, `game_date`, `home_team_id`, `away_team_id` |
| `player_games` | `player_id`, `game_id`, `team_id`, `minutes_played` |
| `players` | `player_id`, `player_name` |
| `teams` | `team_id`, `team_name` |

- Coordinates are in meters on a 105 × 68 pitch. The home team plays from left to right.
- `time_seconds` counts from the start of the period.
- A match in `games` without an action table is ignored everywhere, including in the playing time.
- `minutes_played` is measured in whole minutes on the provider's match clock and summed over both halves, including stoppage time. A half starts with its first event or with the player's introduction. It ends with its last event, the player's substitution, or the player's dismissal, whichever comes first. The value computed by Socceraction differs slightly and selects 94 and 117 instead of 95 and 118 players.

## `ma1_detailed.json` and `ma3.json`

The feeds are stored as delivered. The MA1 file is an object with the key `match`, and the MA3 file is a list; both hold one entry per match with `matchInfo.id` equal to `game_id`. Only the following fields under `liveData` are read:

| Feed | Fields |
|---|---|
| MA1 | `matchDetails.period`: `id`, `lengthMin`, `lengthSec` |
| | `lineUp`: `contestantId`, `formationUsed`, and for each `player` the fields `playerId`, `position`, `positionSide`, `formationPlace` |
| | `card`: `contestantId`, `playerId`, `periodId`, `timeMinSec`, `type` |
| MA3 | `event`: `eventId`, `typeId`, `periodId`, `timeMin`, `timeSec`, `contestantId`, `playerId`, `qualifier` |

[docs/role_reconstruction.md](../docs/role_reconstruction.md) explains how these fields are turned into roles.
