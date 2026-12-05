# Score a target guesser against hand-labeled targets.
#
#   python src/eval_targets.py            tuning sheet (300 dev rows) - use this
#                                         while changing rules
#   python src/eval_targets.py --gold     gold (290 test rows) - run once, at the
#                                         end, after the rules are frozen
#   add --errors to print every wrong guess
#
# Rows with no target ("", "-") are skipped. Labels are lowercased, so
# "Player" and "player" are the same.
#
# self and none are scored as one class ("none"): a player talking to
# themselves hurts no one, so for hostility it is the same as no target.
# Add --four to score all four targets separately.

import argparse

import pandas as pd
from sklearn.metrics import classification_report

from common import LABELS_DIR, RESULTS_DIR
from target_heuristics import guess_target

TARGETS = ["player", "self", "game", "none"]
MERGED = ["player", "game", "none"]
SHEETS = {"tuning": LABELS_DIR / "tuning_sheet.csv", "gold": LABELS_DIR / "gold_targets.csv"}


def load_targets(name):
    sheet = pd.read_csv(SHEETS[name])
    target_col = next(c for c in sheet.columns if c.startswith("target"))
    unsure_col = next(c for c in sheet.columns if c.startswith("unsure"))
    out = pd.DataFrame({
        "id": sheet["id"],
        "message": sheet["message"].fillna("").astype(str),
        "target": sheet[target_col].fillna("").astype(str).str.strip().str.lower(),
        "unsure": sheet[unsure_col].notna(),
    })
    skipped = ~out["target"].isin(TARGETS)
    if skipped.any():
        print(f"skipping {skipped.sum()} rows with no target: "
              f"{sorted(out.loc[skipped, 'target'].unique())}")
    return out[~skipped].reset_index(drop=True)


def merge_self(target):
    return "none" if target == "self" else target


def report(df, pred_col, labels):
    acc = (df["target"] == df[pred_col]).mean()
    print(f"accuracy {acc:.3f}  (n={len(df)})")
    sure = df[~df["unsure"]]
    print(f"accuracy on rows not marked unsure {(sure['target'] == sure[pred_col]).mean():.3f}"
          f"  (n={len(sure)})\n")
    print(classification_report(df["target"], df[pred_col], labels=labels,
                                zero_division=0, digits=3))
    print(pd.crosstab(df["target"], df[pred_col], rownames=["label"],
                      colnames=["guess"], margins=True).to_string())
    return acc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", action="store_true", help="score on gold (once, at the end)")
    ap.add_argument("--errors", action="store_true", help="print every wrong guess")
    ap.add_argument("--four", action="store_true", help="keep self and none apart")
    args = ap.parse_args()
    name = "gold" if args.gold else "tuning"

    df = load_targets(name)
    df["rules"] = df["message"].apply(guess_target)
    labels = TARGETS
    if not args.four:
        df["target"] = df["target"].map(merge_self)
        df["rules"] = df["rules"].map(merge_self)
        labels = MERGED
    print(f"== rule-based targets on the {name} set ({len(labels)} classes) ==")
    report(df, "rules", labels)

    wrong = df[df["target"] != df["rules"]].sort_values(["target", "rules"])
    out = RESULTS_DIR / "errors" / f"targets_rules_{name}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    wrong[["id", "message", "target", "rules", "unsure"]].to_csv(out, index=False)
    print(f"\n{len(wrong)} wrong guesses -> {out.relative_to(RESULTS_DIR.parent)}")
    if args.errors:
        with pd.option_context("display.width", 200, "display.max_colwidth", 80,
                               "display.max_rows", None):
            print(wrong[["message", "target", "rules"]].to_string())
