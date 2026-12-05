# Step 5a: make the two sheets for the target labels (guidelines v2).
#
#   data/labels/gold_targets.csv  the 290 gold rows, add a target to each
#   data/labels/tuning_sheet.csv  300 new messages from the DEV split, add
#                                 hostile (0/1) and target to each
#
# The tuning rows come from dev matches: no model trained on them and they
# don't overlap with the gold (test) matches. Game- and self-aimed messages
# are rare, so the rule guesses are used to pull in more of them. Like the
# gold sample, this is not a natural mix of chat (say so in the paper).
#
# Never overwrites a sheet that already exists, so labels can't be lost.
#
# Run: python src/make_target_sheets.py

import sys

import pandas as pd

from common import GOLD_CSV, LABELS_DIR, ROOT, load_processed
from target_heuristics import guess_target

GOLD_SHEET = LABELS_DIR / "gold_targets.csv"
TUNING_SHEET = LABELS_DIR / "tuning_sheet.csv"
CONTEXT_COL = "context (earlier lines, oldest first)"
# how many tuning rows per rule guess
QUOTAS = {"game": 53, "self": 80, "player": 100, "unknown": 67}

existing = [p for p in (GOLD_SHEET, TUNING_SHEET) if p.exists()]
if existing:
    sys.exit("already exists, not overwriting: "
             + ", ".join(str(p.relative_to(ROOT)) for p in existing))

df = load_processed()

# 1. gold rows: hostile label is already there, only target is new
gold = pd.read_csv(GOLD_CSV).merge(df, on="id")
gold = gold.sample(frac=1, random_state=7)
pd.DataFrame({
    "id": gold["id"],
    CONTEXT_COL: gold["context"],
    "message": gold["text"],
    "hostile (your gold label)": gold["gold_label"],
    "target (player / self / game / none)": "",
    "unsure (x)": "",
    "notes": "",
}).to_csv(GOLD_SHEET, index=False)

# 2. tuning rows from the dev split
dev = df[(df["split"] == "dev") & df["label"].notna()].copy()
dev = dev[dev["text"].str.strip() != ""]
dev["lower"] = dev["text"].str.lower().str.strip()
dev = dev.drop_duplicates("lower")
dev = dev[~dev["lower"].isin(set(gold["text"].str.lower().str.strip()))]
dev["target_guess"] = dev["text"].apply(guess_target)
# half of each group from messages CONDA calls toxic or that swear,
# so the hard cases (swearing that isn't hostile) show up
dev["hard"] = (dev["label"] == 1) | (dev["has_profanity"] == 1)

picked = []
for guess, n in QUOTAS.items():
    pool = dev[dev["target_guess"] == guess]
    hard = pool[pool["hard"]]
    take_hard = hard.sample(n=min(n // 2, len(hard)), random_state=7)
    rest = pool.drop(take_hard.index)
    take_rest = rest.sample(n=min(n - len(take_hard), len(rest)), random_state=7)
    picked += [take_hard, take_rest]
sample = pd.concat(picked).sample(frac=1, random_state=7)

pd.DataFrame({
    "id": sample["id"],
    CONTEXT_COL: sample["context"],
    "message": sample["text"],
    "hostile (1 = hostile toward a player, 0 = not)": "",
    "target (player / self / game / none)": "",
    "edge_case (enemy_trash_talk / mutual_hostility)": "",
    "unsure (x)": "",
    "notes": "",
}).to_csv(TUNING_SHEET, index=False)

print(f"{GOLD_SHEET.relative_to(ROOT)}: {len(gold)} rows")
print(f"{TUNING_SHEET.relative_to(ROOT)}: {len(sample)} rows")
print(sample["target_guess"].value_counts().to_string())
