# Guess who a message is aimed at: player, self or game, from the Dota 2 word
# lists in resources/dota2/. Returns "unknown" when there are no cues, and those
# rows are left out when training the target output.
#
# Rules, checked in this order (first match wins):
#   1. player: "you/u/ur", "he/him/they", a hero nickname, a role (mid, carry,
#      sup), a group word (team, guys), an insult (noob, idiot), or a word that
#      is only said to players (ez, gj)
#   2. game:   lag, server, valve, creeps, trees, towers, roshan ...
#   3. self:   i / im / my / me, "my bad", or a message that is only swearing
#      and exclamations ("wtf", "FUCKING HELL") - the speaker venting
#   4. unknown
#
# The script also builds "target-corrected" hostility labels: a message CONDA
# calls toxic (E/I) but which is aimed at the game or at the speaker becomes 0,
# because our labeling rules say those are not hostile. We check on gold.csv
# whether the corrected labels agree with our hand labels better than CONDA's.
#
# Run: python src/target_heuristics.py

import csv
import re

import pandas as pd

from common import GOLD_CSV, PROFANITY_RE, ROOT, load_processed

DOTA_DIR = ROOT / "resources" / "dota2"
TARGET_CSV = ROOT / "data" / "processed" / "conda_targets.csv"

SECOND_PERSON = {"you", "u", "ur", "your", "youre", "you're", "yours", "urself",
                 "yourself", "ya", "yall", "y'all", "ye", "uu"}
THIRD_PERSON = {"he", "him", "his", "hes", "he's", "she", "her", "they", "them",
                "their", "theyre", "they're", "guy", "dude", "bro", "kid", "this guy"}
# insults that are always about a person (on top of game_lingo's hostile_signal words)
INSULTS = {"idiot", "idiots", "moron", "morons", "retard", "retarded", "autist",
           "autistic", "loser", "losers", "clown", "bot", "bots",
           "braindead", "kid", "kids", "peruvian", "peru",
           "russian", "russians", "monkey", "monkeys",
           # swearing that is always aimed at someone
           "stfu", "gtfo", "kys", "fag", "faggot", "faggots", "sucker", "cunt", "cunts"}
INTERJECTIONS = {"lol", "lmao", "rofl", "omg", "oh", "god", "jesus", "holy", "hell",
                 "damn", "dam", "wow", "what", "the", "actual", "no", "nooo", "noo",
                 "ah", "ahh", "argh", "ugh", "fml", "why", "come", "on", "bruh", "man",
                 "f", "ffs", "xd", "wat", "omfg", "a", "s", "so"}
# words that mean "this specific hero/player" before an ambiguous hero nickname
DETERMINERS = {"this", "that", "the", "our", "ur", "your", "their", "enemy", "fucking"}
FIRST_PERSON = {"i", "im", "i'm", "me", "my", "mine", "myself", "ive", "i've",
                "id", "i'd", "ill", "i'll"}


def read_rows(name):
    with open(DOTA_DIR / name, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_cues():
    cues = {"player": set(), "game": set(), "self": set()}
    ambiguous_heroes = set()
    # hero nicknames point to the player on that hero. Ambiguous ones ("void",
    # "storm") only count after "this/the/our ..." (see find_cues)
    for hero in read_rows("heroes.csv"):
        ambiguous = set(hero["ambiguous"].split("|"))
        for alias in hero["aliases"].split("|"):
            if alias in ambiguous:
                ambiguous_heroes.add(alias)
            elif alias:
                cues["player"].add(alias)
    hostile_words = set()
    for row in read_rows("game_lingo.csv"):
        if row["target_hint"] in cues:
            cues[row["target_hint"]].add(row["term"])
        if row["hostility_hint"] == "hostile_signal":
            hostile_words.add(row["term"])
    cues["player"] |= SECOND_PERSON | THIRD_PERSON | INSULTS
    cues["self"] |= FIRST_PERSON
    return cues, ambiguous_heroes, hostile_words | INSULTS


CUES, AMBIGUOUS_HEROES, HOSTILE_WORDS = load_cues()


def tokens(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def find_cues(text, kind):
    # single words and 2-3 word phrases ("my bad", "pos 1", "this game")
    words = tokens(text)
    grams = set(words)
    for n in (2, 3):
        grams |= {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}
    found = grams & CUES[kind]
    if kind == "player":
        found |= {w for prev, w in zip(words, words[1:])
                  if prev in DETERMINERS and w in AMBIGUOUS_HEROES}
    return sorted(found)


def only_venting(text):
    # every word is swearing or an exclamation: "wtf", "oh shit", "FUCKING HELL"
    words = tokens(text)
    return bool(words) and all(w in INTERJECTIONS or PROFANITY_RE.fullmatch(w)
                               for w in words)


def has_insult(text):
    words = tokens(text)
    grams = set(words) | {" ".join(words[i:i + 2]) for i in range(len(words) - 1)}
    return bool(grams & HOSTILE_WORDS)


def guess_target(text):
    for kind in ["player", "game", "self"]:
        if find_cues(text, kind):
            return kind
    if only_venting(text):
        return "self"
    return "unknown"


def corrected_label(conda_label, target, text):
    # CONDA says toxic, but it's aimed at the game or the speaker and has no
    # insult in it -> not hostile under our rules
    if conda_label == 1 and target in ("game", "self") and not has_insult(text):
        return 0
    return conda_label


def agreement(a, b):
    return round(float((a == b).mean()), 3)


if __name__ == "__main__":
    df = load_processed()
    df = df[df["label"].notna()].copy()
    df["label"] = df["label"].astype(int)
    df["target_guess"] = df["text"].apply(guess_target)
    df["label_corrected"] = [corrected_label(l, t, x) for l, t, x in
                             zip(df["label"], df["target_guess"], df["text"])]
    df[["id", "split", "target_guess", "label", "label_corrected"]].to_csv(TARGET_CSV, index=False)
    print("wrote", TARGET_CSV.relative_to(ROOT))

    print("\ntarget guesses on CONDA:")
    print(df["target_guess"].value_counts().to_string())
    flipped = (df["label"] != df["label_corrected"])
    print(f"\nCONDA hostile labels flipped to 0 (aimed at game/self): {flipped.sum()} "
          f"of {(df['label'] == 1).sum()}")
    print(pd.crosstab(df.loc[flipped, "target_guess"], df.loc[flipped, "has_profanity"],
                      rownames=["target"], colnames=["has_profanity"]).to_string())

    # does the correction move CONDA closer to our hand labels?
    gold = pd.read_csv(GOLD_CSV).merge(df, on="id")
    print(f"\non gold.csv ({len(gold)} rows), agreement with our hand labels:")
    print("  CONDA labels:     ", agreement(gold["gold_label"], gold["label"]))
    print("  corrected labels: ", agreement(gold["gold_label"], gold["label_corrected"]))
    for prof, part in gold.groupby("has_profanity"):
        print(f"  has_profanity={prof} (n={len(part)}): CONDA "
              f"{agreement(part['gold_label'], part['label'])} -> corrected "
              f"{agreement(part['gold_label'], part['label_corrected'])}")
