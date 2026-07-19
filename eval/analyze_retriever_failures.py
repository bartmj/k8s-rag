import json
from collections import Counter
from pathlib import Path


EVALUATION_PATH = Path("eval/results/retriever/retriever_evaluation.json")


with EVALUATION_PATH.open(encoding="utf-8") as f:
    evaluation = json.load(f)

failures = evaluation["failures"]

ranks = [
    failure["gold_rank_in_top_20"]
    for failure in failures
]

counter = Counter(ranks)

print(counter)