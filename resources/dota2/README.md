# Dota 2 terms

Word lists the target heuristics and the demo use to tell whether a sentence is aimed
at a player, at the speaker, or at the game.

| File | What it has | Made by |
|---|---|---|
| `heroes.csv` | 127 heroes: official name, roles, nicknames players use (`am`, `sf`, `qop`), and which nicknames are also everyday words | `src/build_dota_terms.py` |
| `items.csv` | Items: official name and short forms (`bkb`, `aghs`, `mkb`) | `src/build_dota_terms.py` |
| `abilities.csv` | Hero abilities (`Duel`, `Shackles`, `Rage`) | `src/build_dota_terms.py` |
| `game_lingo.csv` | Roles, game objects, slang and insults, each with a `target_hint` (player / self / game / none) and a `hostility_hint` (friendly / neutral / hostile_signal) | written by hand |

Multiple nicknames in one cell are separated by `|`. The `ambiguous` column lists
nicknames that also mean something else (`np` = no problem, `bs` = bullshit), so a
match on those is weak evidence.

Official names come from [odota/dotaconstants](https://github.com/odota/dotaconstants),
pinned to one commit in the script. Nicknames were written by hand and checked against
the words CONDA tags as heroes (C) and Dota terms (D):

```
python src/build_dota_terms.py --check
CONDA hero words: 6298/6422 tagged tokens covered (98.1%)
CONDA Dota words: 1553/1672 tagged tokens covered (92.9%)
```

A `target_hint` is a hint, not a label. "pudge" usually means the player on Pudge, but
"hook the creep" mentions a game object while talking to a teammate.
