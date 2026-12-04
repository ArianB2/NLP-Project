# Turn the BEGIN_RESULTS ... END_RESULTS text printed by the Colab notebook
# back into prediction files, so evaluate.py can run without a GPU.
#
# Save the copied text to a file, then run:
#   python src/import_colab_results.py colab_output.txt
#
# The export has the 0/1 prediction for every test message and the score
# only for the hand-labeled ones. For the other test messages the score
# column is filled with the prediction itself (only used for error examples).

import json
import re
import sys

import pandas as pd

from common import PRED_DIR, RESULTS_DIR, load_processed

text = open(sys.argv[1]).read()
blob = re.search(r"BEGIN_RESULTS(.*)END_RESULTS", text, re.S).group(1)
out = json.loads(blob)

df = load_processed()
test_ids = df[df["split"] == "test"].sort_values("id")["id"].tolist()
first, last, n = out["test_ids_first_last"]
assert (test_ids[0], test_ids[-1], len(test_ids)) == (first, last, n), "test split doesn't match"

PRED_DIR.mkdir(parents=True, exist_ok=True)
for key in ["toxicbert_A", "toxicbert_B", "distilbert_msg", "distilbert_ctx"]:
    bits = out[key]["bits"]
    assert len(bits) == n
    scores = {int(k): v for k, v in out[key]["gold_scores"].items()}
    preds = pd.DataFrame({"id": test_ids, "pred": [int(b) for b in bits]})
    preds["score"] = [scores.get(i, float(p)) for i, p in zip(preds["id"], preds["pred"])]
    preds[["id", "score", "pred"]].to_csv(PRED_DIR / f"{key}.csv", index=False)
    print(key, "->", preds["pred"].mean().round(3), "flagged")

pd.DataFrame(out["toxicbert_gold"]).to_csv(RESULTS_DIR / "toxicbert_scores_gold.csv", index=False)
print("done. now run: python src/evaluate.py && python src/make_figures.py")
