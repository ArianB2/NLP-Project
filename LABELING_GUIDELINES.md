# Labeling guidelines (v2)

**Question for every row:** Is this message hostile toward another player (or a group of players)?

- **1 = hostile toward a player.** The speaker insults, mocks, blames, threatens, or tries to drive off another player or the team.
- **0 = not hostile toward a player.** Everything else.

Read the context lines first. `self` = the same player, `ally` = a teammate, `enemy` = the other team. Then label the **message** only. The context helps you work out who the message is aimed at, but a hostile context line does not make a calm reply hostile.

## Label 1 (hostile)

| Type | Example |
|---|---|
| Direct insult, with or without swearing | "mid noob", "u are trash", "fuck off sf" |
| Blame aimed at a player | "u lost us the game necro" |
| Mocking or sarcasm aimed at a player | "great ult genius", "whine more guys" |
| Telling a player to leave or stop talking | "uninstall", "shut up" |
| Threats, including in-game ones aimed at the person | "i will report u and ruin ur game" |
| Report request **with** an insult | "report mid plz noooob" |
| "ez" or "gg ez" said **to** the other team as a taunt | "ez noobs" |

## Label 0 (not hostile)

| Type | Example |
|---|---|
| Swearing at the game, Valve, lag, or a hero/creep/tree | "stupid valve", "my shit is lagging", "fucking tree" |
| Swearing at yourself | "fuck i missed", "im so bad" |
| Plain surprise or frustration | "wtf", "damn", "LOL WTF" |
| Friendly banter between teammates when the context shows it's friendly | "noob :D" after "lol nice try" |
| Game talk and requests without insults | "report mid" (no insult), "pause pls", "go rosh" |
| Neutral or positive chat | "gg wp", "ty", "nice" |

## Tie-breakers

1. **Who is the target?** If it's a player or the team, lean 1. If it's the game, Valve, the speaker, or nobody, it's 0.
2. **Profanity alone is never enough** for a 1. "fuck" by itself is 0.
3. **No profanity is not a reason for 0.** "nice brain" said to a feeding teammate is 1.
4. **Can't tell?** Put an `x` in the unsure column and choose your best guess. If you truly can't guess, leave the label blank and it will be skipped.
5. **Non-English messages:** label them only if you understand them. Otherwise leave blank and mark unsure.

## Target (v2): who is the speaker talking to or about?

Every row also gets a `target` label. Pick one:

| Target | Meaning | Examples |
|---|---|---|
| `player` | A teammate, an enemy, or a group of players. A hero name, role or "you" usually means the player. | "mid why did you dive", "pudge stop feeding", "ez noobs", "gg wp" |
| `self` | The speaker talks to themselves or about their own play. | "fuck i missed", "my bad", "im so bad at this hero" |
| `game` | The game, Valve, lag, the server, or a game object (creep, tree, tower, Roshan). | "stupid valve", "this lag is insane", "fucking tree" |

Target is about who the words are aimed at, not who can hear them. Trash talk about an
enemy said to your team ("this pa is garbage") is `player`. The Dota 2 term lists in
`resources/dota2/` say which words point to a player (heroes, roles) and which point
to the game (creeps, towers, lag).

## Edge cases (v2)

These are cases where we don't think a single right answer exists. Label them by the
rules above, then also mark them in the `edge_case` column so we can report them
separately instead of hiding them in the main numbers.

| Code | Case | How we label it now |
|---|---|---|
| `enemy_trash_talk` | Trash talk aimed at the enemy team ("ez", "gg ez noobs", "cry more"). | `hostile = 1`, `target = player`. It is hostility toward a player. But a lot of players see it as part of the fun, so we don't know how strictly it should be restricted. We report it as its own slice. |
| `mutual_hostility` | Two players are hostile to each other and the target hits back ("shut up feeder" after being called trash). | Label each message on its own. A hostile reply is still `1`. Open question: if the other player can hold their own, is the exchange as a whole a problem? We don't decide that here. We mark the rows and report them separately. |

## Process

1. Both of us label the same 50 shared rows first (they are mixed into each sheet), without talking about them.
2. Run `python src/agreement.py` to get Cohen's kappa and the list of disagreements.
3. Talk through each disagreement, fill in `final_label`, and update these guidelines if a new rule came up (bump the version).
4. Then label the rest of your own sheet.

Do not open `data/labels/sample_key.csv` while labeling. It shows the CONDA label for each row.
