"""Compare search methods. No LLM needed, except for eval/make_queries.py beforehand.

python eval/run_retrieval.py [--file questions.jsonl] [bm25 dense hybrid]

raw        the user's question as typed
rewritten  the Chinese and English searches from make_queries.py (what the agent does)

hit@k: share of questions with a correct passage in the top k.
MRR@10: average of 1 / rank of the first correct passage.
"""
import argparse
import json

from common import HERE, is_gold, read_jsonl, share

from campusguide.retrieval import Retriever


def first_rank(chunks, gold) -> int | None:
    return next((r for r, c in enumerate(chunks, 1) if is_gold(c.to_dict(), gold)), None)


def evaluate(retriever: Retriever, questions: list[dict], queries: dict | None = None) -> dict:
    ranks = [
        first_rank(retriever.search(queries[q["question"]] if queries else [q["question"]], k=10),
                   q["gold"])
        for q in questions
    ]
    return {
        **{f"hit@{k}": sum(r is not None and r <= k for r in ranks) for k in (1, 5)},
        "mrr": sum(1 / r for r in ranks if r) / len(ranks),
        "missed": [q["id"] for q, r in zip(questions, ranks) if r is None or r > 5],
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("modes", nargs="*", default=["bm25", "dense", "hybrid"])
    ap.add_argument("--file", default="questions.jsonl")
    args = ap.parse_args()
    questions = [q for q in read_jsonl(args.file) if q["gold"]]
    path = HERE / "queries.json"
    saved = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    variants = {"raw": None}
    if all(q["question"] in saved for q in questions):
        variants["rewritten"] = saved
    else:
        print("Only raw questions: run eval/make_queries.py to add the rewritten searches.\n")
    for mode in args.modes:
        retriever = Retriever.build(mode)
        for variant, queries in variants.items():
            for lang in ("en", "zh"):
                subset = [q for q in questions if q["lang"] == lang]
                if subset:
                    r = evaluate(retriever, subset, queries)
                    print(f"{mode:7}{variant:10}{lang}  hit@5 {share(r['hit@5'], len(subset)):26}"
                          f" hit@1 {r['hit@1']:>2}  MRR {r['mrr']:.2f}  missed {r['missed']}")
        if retriever.vectors:
            retriever.vectors.client.close()  # one client per folder
