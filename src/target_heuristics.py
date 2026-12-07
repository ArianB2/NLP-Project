# Guess who a message is aimed at: player, self, game or none, from the Dota 2
# word lists in resources/dota2/. Returns "none" when there are no cues.
#
# Rules, checked in this order (first match wins):
#   1. player: "you/u/ur", "he/him/they", a hero nickname, a role (mid, carry,
#      sup), a group word (team, guys), an insult (noob, idiot), swearing aimed
#      at a person (bitch, fucker), a nationality (russian), a taunt phrase
#      (acc buyer, free mmr), or a word only said to players (ez, gj)
#   2. game:   lag, server, valve, "this game" always; map words (rosh, creeps,
#      towers, courier) only next to a complaint word ("fucking tree"), since
#      on their own they are just strategy talk ("why rosh?")
#   3. player: "me" after a verb someone else does to the speaker, with no
#      i/im/my ("kill me", "1v1 me", "dont hate me"). Not "fuck me", "thats me"
#   4. self:   i / im / my / me, "my bad", or a message that is only swearing
#      and exclamations ("wtf", "FUCKING HELL") - the speaker venting
#   5. none
#
# Target and hostility are kept apart: a nationality or "you" says who the
# message is about, only HOSTILE_WORDS (insults, taunts, swearing at a person)
# say it is hostile. The insults and taunts come from resources/insults.csv
# (rows marked keep = y), split into strong insults and mild taunts.
#
# Stretched words are matched too: "EZZZZ" -> ez, "laggg" -> lag, "noooob" -> noob.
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
INSULTS_CSV = ROOT / "resources" / "insults.csv"
TARGET_CSV = ROOT / "data" / "processed" / "conda_targets.csv"

SECOND_PERSON = {"you", "u", "ur", "your", "youre", "you're", "yours", "urself",
                 "yourself", "ya", "yall", "y'all", "ye", "uu"}
THIRD_PERSON = {"he", "him", "his", "hes", "he's", "she", "her", "they", "them",
                "their", "theyre", "they're", "guy", "dude", "bro", "kid", "this guy"}
# swear words that name a person. PROFANITY_RE matches them too, but they are
# not venting: "bitch pls", "pussies", "slut" are said to someone
PLAYER_SWEARS = {"bitch", "bitches", "bitchez", "biatch", "pussy", "pussies", "slut",
                 "sluts", "whore", "whores", "fucker", "fuckers", "motherfucker",
                 "motherfuckers", "dick", "dickhead", "nigga", "niggas", "asshole",
                 "assholes"}
# say who the message is about, but are not hostile on their own
NATIONALITIES = {"russian", "russians", "ruski", "peru", "peruvian", "peruvians",
                 "canadian", "canadians", "filipino", "filipinos", "pinoy", "brazilian",
                 "brazilians", "ukrainian", "ukrainians", "chinese", "gringo", "gringos"}
# game words that are a target on their own. The other game words in
# game_lingo.csv (rosh, creeps, towers, courier ...) need a COMPLAINT next to them
STRONG_GAME = {"lag", "lagging", "laggy", "ping", "server", "servers", "valve", "volvo",
               "gaben", "matchmaking", "patch", "bug", "bugged", "this game", "dota",
               "dota2", "league"}
# verbs before "me" that mean another player acted on the speaker
ME_VERBS = {"kill", "killed", "killing", "kills", "gank", "ganked", "ganking", "1v1",
            "doom", "doomed", "hate", "hates", "give", "gift", "chase", "chasing",
            "focus", "focused", "report", "reported", "flame", "flaming", "blame",
            "blaming", "stun", "stunned", "trap", "trapping", "trapped", "hook",
            "hooked", "fucked", "screwed", "ks", "steal", "stole", "follow",
            "following", "dive", "dived", "dove", "ignore", "ignoring", "ban", "from"}
COMPLAINT = {"bs", "stupid", "broken", "op", "imba", "rigged", "cancer", "worst",
             "trash", "garbage", "useless", "wtf", "retarded", "dumb", "shitty",
             "fucking", "fuckin", "fking", "fkin", "sucks", "suck", "dogshit"}
# insults that describe anything ("stupid valve", "this void is trash"): they
# make a message hostile but don't say who it is aimed at, so they are not
# player cues. The rest of the message decides the target
DESCRIBERS = {"stupid", "dumb", "useless", "worst", "trash", "garbage", "cancer",
              "suck", "sucks", "dogshit", "piece of shit", "ruining", "on purpose",
              "easiest"}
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


def load_insults():
    # resources/insults.csv, rows marked keep = y -> {"strong": {...}, "mild": {...}}
    table = pd.read_csv(INSULTS_CSV)
    table["strength"] = table["strength"].str.strip().str.lower()
    keep = table["keep (y/n)"].astype(str).str.strip().str.lower() == "y"
    bad = set(table.loc[keep, "strength"]) - {"strong", "mild"}
    assert not bad, f"strength must be strong or mild in {INSULTS_CSV.name}: {bad}"
    kept = table[keep]
    return {level: set(kept.loc[kept["strength"] == level, "term"].str.strip().str.lower())
            for level in ("strong", "mild")}


INSULTS = load_insults()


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
    for row in read_rows("game_lingo.csv"):
        if row["target_hint"] in cues:
            cues[row["target_hint"]].add(row["term"])
    insults = INSULTS["strong"] | INSULTS["mild"]
    cues["player"] |= (SECOND_PERSON | THIRD_PERSON | (insults - DESCRIBERS)
                       | PLAYER_SWEARS | NATIONALITIES)
    cues["self"] |= FIRST_PERSON | {"sorry", "sry"}
    return cues, ambiguous_heroes, insults | PLAYER_SWEARS


CUES, AMBIGUOUS_HEROES, HOSTILE_WORDS = load_cues()


def tokens(text):
    return re.findall(r"[a-z0-9']+", text.lower())


def squeeze(words, keep):
    # cut a letter repeated 3+ times down to `keep` copies: "ezzz" -> "ez"
    return [re.sub(r"(.)\1{2,}", r"\1" * keep, w) for w in words]


def word_forms(text):
    # the words as written, plus the two squeezed versions
    words = tokens(text)
    return [words, squeeze(words, 1), squeeze(words, 2)]


def grams(text, sizes=(1, 2, 3)):
    # single words and 2-3 word phrases ("my bad", "pos 1", "this game")
    out = set()
    for words in word_forms(text):
        for n in sizes:
            out |= {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}
    return out


def find_cues(text, kind):
    found = grams(text) & CUES[kind]
    if kind == "player":
        words = tokens(text)
        found |= {w for prev, w in zip(words, words[1:])
                  if prev in DETERMINERS and w in AMBIGUOUS_HEROES}
    return sorted(found)


def is_complaint(word):
    return word in COMPLAINT or PROFANITY_RE.fullmatch(word) is not None


def game_target(text):
    # strong game words always count, map words only next to a complaint
    found = find_cues(text, "game")
    if any(w in STRONG_GAME for w in found):
        return True
    return bool(found) and any(is_complaint(w) for w in grams(text, sizes=(1,)))


def me_as_object(text):
    # "kill me", "1v1 me", "dont hate me": no i/im/my, and "me" comes right
    # after a verb another player does to the speaker
    words = squeeze(tokens(text), 1)
    if any(w in FIRST_PERSON and w != "me" for w in words):
        return False
    return any(w == "me" and prev in ME_VERBS for prev, w in zip(words, words[1:]))


def only_venting(text):
    # every word is swearing or an exclamation: "wtf", "oh shit", "FUCKING HELL"
    words = squeeze(tokens(text), 1)
    return bool(words) and all(
        w in INTERJECTIONS or (PROFANITY_RE.fullmatch(w) and w not in PLAYER_SWEARS)
        for w in words)


def has_insult(text):
    return bool(grams(text) & HOSTILE_WORDS)


def has_person_insult(text):
    # an insult that can only be about a person ("idiot", not "stupid")
    return bool(grams(text) & (HOSTILE_WORDS - DESCRIBERS))


def insult_counts(text):
    # how many different strong insults and mild taunts are in the message.
    # Swearing at a person (bitch, fucker) counts as strong.
    found = grams(text)
    strong = found & (INSULTS["strong"] | PLAYER_SWEARS)
    mild = (found & INSULTS["mild"]) - strong
    return len(strong), len(mild)


def guess_target(text):
    if find_cues(text, "player"):
        return "player"
    # game before "me after a verb": "this lag is killing me" is about the game
    if game_target(text):
        return "game"
    if me_as_object(text):
        return "player"
    if find_cues(text, "self") or only_venting(text):
        return "self"
    return "none"


def corrected_label(conda_label, target, text):
    # CONDA says toxic, but it's aimed at the game or the speaker and has no
    # insult that can only be about a person -> not hostile under our rules
    if conda_label == 1 and target in ("game", "self") and not has_person_insult(text):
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
