# Role reconstruction

The position-aware evaluation needs to know which of the 24 position–side roles of Table A.1 a player occupied at the time of every action. `src/soccermixplus/roles.py` reconstructs these roles from the line-ups and events of the provider.

## Sources

| Information | Source |
|---|---|
| Role of a starter | MA1 `position`, `positionSide`, and `formationPlace` |
| Formation at kick-off | MA3 event 34, qualifier 130; MA1 `formationUsed` if the event is missing |
| Player leaving the pitch | MA3 events 18 and 20; MA1 cards `RC` and `Y2C` that name a player |
| Player entering the pitch | MA3 event 19 with the formation slot (qualifier 145) and the declared broad position, position, and side (44, 292, 293) |
| Change of formation | MA3 event 40 with the formation (130), the players (30), and their slots (131) |
| Period lengths | MA1 `lengthMin` and `lengthSec` |

## Roles of formation slots

A formation has eleven numbered slots. The role of each slot is learned from the starting line-ups of all loaded seasons, and an error is raised if two line-ups disagree. The formations 4-1-2-1-2 (identifier 3) and 4-3-1-2 (identifier 23) occur only after a change of formation, so their slots follow the formation diagrams of the provider. Strikers on the left and right are assigned to the sides Left/Centre and Centre/Right.

## Timeline

1. The time of an event is the total length of the preceding periods plus the time since the nominal start of its period (0, 45, 90, or 105 minutes). Times before the nominal start are set to it.
2. The eleven starters hold their roles from kick-off.
3. Changes are applied in temporal order. Within the same second, players leave first, then players enter, and then formations change.
4. A player who enters receives a role as described below. A change of formation ends all current roles of the team and assigns the listed players to the slots of the new formation. Slot 0 means that a player is not on the pitch.
5. All roles end with the match.

An action belongs to the role that its player holds at that moment; at the exact time of a change, the new role applies. Actions without a role remain in all player and team vectors that do not depend on roles.

## Two role assignments

The two views of the evaluation assign the same roles except to substitutes.

**Role mixture.** A substitute takes the role of the assigned slot.

**Role matching.** A substitute takes the role of the slot only if the position declared in the event confirms it. Otherwise the player has no role until the next change of formation.

| Qualifier 292 | Declared position | Confirms the slot roles |
|:---:|---|---|
| 1 | Goalkeeper | Goalkeeper |
| 2 | Wing back | Wing Back |
| 3 | Full back | Defender, Wing Back |
| 4 | Central defender | Defender |
| 5 | Defensive midfielder | Defensive Midfielder |
| 6 | Attacking midfielder | Attacking Midfielder |
| 7 | Central midfielder | Midfielder, Defensive Midfielder, Attacking Midfielder |
| 8 | Winger | Midfielder, Attacking Midfielder, Striker |
| 9 | Striker | Striker |
| 10 | Second striker | Striker, Attacking Midfielder |

The declared side (qualifier 293) must also share at least one of Left, Centre, and Right with the side of the slot. If the declared position or side is missing, or if a winger or second striker does not match the slot, the broad position in qualifier 44 decides: Goalkeeper, Defender (including Wing Back), Midfielder (including Defensive and Attacking Midfielder), or Forward (Striker).

| | 2023 | 2024 |
|---|:---:|:---:|
| Actions with a role, role mixture | 99.998% | 99.999% |
| Actions with a role, role matching | 96.76% | 95.37% |

## Sparse role observations

- **Role mixture.** The representative roles are the up to three roles with the longest playing time in 2023; ties follow the order of Table A.1. The styles of the candidate team in these roles are averaged with equal weight. Roles that the team did not use in 2024 are left out.
- **Role matching.** The weight of a role is its share of the player's match–role appearances in 2023. If the candidate team did not use the role in 2024, its distance is 2, the largest possible distance between two normalized vectors.
- **Roles without actions.** A player can hold a role without any embedded action in it. For the mixture models, this role also receives the distance 2. For Player Vectors and VAEP, it is compared as a zero vector, which gives the distance 1. The setting `compare_empty_roles` in the configuration files controls this rule. It concerns 21 of the 617 player–role pairs (24 for Player Vectors).

The whole-team vector never replaces a missing role.
