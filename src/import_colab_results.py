# Step 3b: bring the Colab predictions back into the repo.
#
# The last cell of notebooks/run_pipeline_colab.ipynb prints
# BEGIN_RESULTS{...}END_RESULTS. Paste that whole line into a text file and run:
#
#   python src/import_colab_results.py path/to/colab_results.txt
#
# It writes results/predictions/<system>.csv (id, score, pred) for every system.
# `pred` is there for every test message. `score` is only there for the gold rows,
# because the export keeps only those, so it's blank everywhere else.

import json
import re
import sys

import pandas as pd

from common import PRED_DIR, load_processed

text = open(sys.argv[1]).read()
match = re.search(r"BEGIN_RESULTS(.*?)END_RESULTS", text, re.S)
if not match:
    sys.exit("no BEGIN_RESULTS ... END_RESULTS block found")
data = json.loads(match.group(1))

df = load_processed()
test_ids = df[df["split"] == "test"].sort_values("id")["id"].tolist()
first, last, n = data["test_ids_first_last"]
if (test_ids[0], test_ids[-1], len(test_ids)) != (first, last, n):
    sys.exit(f"test split differs from Colab's: local {test_ids[0]}..{test_ids[-1]} "
             f"({len(test_ids)}), Colab {first}..{last} ({n}). Re-run prepare_data.py?")

PRED_DIR.mkdir(parents=True, exist_ok=True)
for key in ["toxicbert_A", "toxicbert_B", "distilbert_msg", "distilbert_ctx"]:
    if key not in data:
        print("missing", key)
        continue
    bits = data[key]["bits"]
    if len(bits) != n:
        sys.exit(f"{key}: {len(bits)} predictions, expected {n}")
    scores = {int(i): s for i, s in data[key]["gold_scores"].items()}
    out = pd.DataFrame({"id": test_ids, "pred": [int(b) for b in bits]})
    out["score"] = out["id"].map(scores)
    out[["id", "score", "pred"]].to_csv(PRED_DIR / f"{key}.csv", index=False)
    print(f"{key}: {out['pred'].sum()} of {n} flagged hostile, {len(scores)} gold scores")
