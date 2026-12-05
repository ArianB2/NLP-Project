# Is a model really better than DistilBERT (message), or is it luck?
# On our 290 hand labels, count the messages where only one of the two models
# is right. If the new model fixes many more than it breaks, the difference is
# real. The sign test turns that into a p-value (below 0.05 = real).
#
# Run: python src/sign_test.py

import pandas as pd
from scipy.stats import binomtest

from common import GOLD_CSV, PRED_DIR

BASE = "distilbert_msg"
OTHERS = {
    "distilbert_ctx": "DistilBERT (context)",
    "target_aware_insults": "Ablation: insults only",
    "target_aware_target": "Ablation: target only",
    "target_aware": "Target-aware (ours)",
    "target_aware_lr": "Target-aware LR (ours)",
}

gold = pd.read_csv(GOLD_CSV)
base = gold.merge(pd.read_csv(PRED_DIR / f"{BASE}.csv"), on="id")
print(f"compared with DistilBERT (message) on {len(gold)} hand-labeled messages\n")
print(f"{'system':<26}{'fixes':>6}{'breaks':>8}{'p-value':>9}")
for key, name in OTHERS.items():
    other = gold.merge(pd.read_csv(PRED_DIR / f"{key}.csv"), on="id")
    m = base.merge(other, on=["id", "gold_label"], suffixes=("_base", "_new"))
    fixes = int(((m.pred_new == m.gold_label) & (m.pred_base != m.gold_label)).sum())
    breaks = int(((m.pred_base == m.gold_label) & (m.pred_new != m.gold_label)).sum())
    p = binomtest(fixes, fixes + breaks).pvalue if fixes + breaks else 1.0
    print(f"{name:<26}{fixes:>6}{breaks:>8}{p:>9.3f}")
