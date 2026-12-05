# Compare the two DistilBERT models on our hand labels: where did adding the
# 3 earlier chat lines fix a mistake, and where did it cause one?
#
# Run: python src/compare_context.py          (add --censor to star out swear words)

import re
import sys

import pandas as pd

from common import GOLD_CSV, PRED_DIR, PROFANITY_RE, load_processed

censor = "--censor" in sys.argv


def clean(text):
    if not censor:
        return text
    # keep the first letter, replace vowels with *, so the word stays readable
    star = lambda m: m.group(0)[0] + re.sub(r"[aeiouAEIOU]", "*", m.group(0)[1:])
    text = PROFANITY_RE.sub(star, text)
    return re.sub(r"\bf\w*ck\w*", star, text, flags=re.I)  # misspellings like "fiuck"


df = load_processed().merge(pd.read_csv(GOLD_CSV), on="id")
msg = pd.read_csv(PRED_DIR / "distilbert_msg.csv").rename(columns={"pred": "msg", "score": "msg_score"})
ctx = pd.read_csv(PRED_DIR / "distilbert_ctx.csv").rename(columns={"pred": "ctx", "score": "ctx_score"})
d = df.merge(msg, on="id").merge(ctx, on="id")

fixed = d[(d["ctx"] == d["gold_label"]) & (d["msg"] != d["gold_label"])]
broke = d[(d["msg"] == d["gold_label"]) & (d["ctx"] != d["gold_label"])]
print(f"test messages: {len(d)}")
print(f"context fixed a mistake: {len(fixed)}")
print(f"context caused a mistake: {len(broke)}")

# sign test on the messages where the two models disagree
from scipy.stats import binomtest
n = len(fixed) + len(broke)
p = binomtest(len(fixed), n, 0.5).pvalue
print(f"sign test on {n} disagreements: p = {p:.2f}")

for name, part in [("fixed by context", fixed), ("broken by context", broke)]:
    print(f"\n{name}:")
    part = part.assign(change=(part["ctx_score"] - part["msg_score"]).abs()).sort_values("change", ascending=False)
    for r in part.head(3).itertuples():
        print(f"  label {r.gold_label} | msg {r.msg_score:.2f} -> ctx {r.ctx_score:.2f} | {clean(r.text)[:45]}")
        print(f"      context: {clean(r.context)[:80]}")
