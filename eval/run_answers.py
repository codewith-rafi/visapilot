"""Ask every question and check the sources. Needs an LLM key and costs tokens.

python eval/run_answers.py --system agent|rag|full [--file questions.jsonl]

A question passes if a cited passage is a correct one, or, for a question that the
documents cannot answer, if the assistant says so. This does not judge the wording:
read eval/results/ and mark the answers yourself as well."""
import argparse

from common import is_gold, print_cost, read_jsonl, run_and_save, share

from campusguide.agent import CampusAgent
from campusguide.retrieval import Retriever

ap = argparse.ArgumentParser()
ap.add_argument("--system", choices=["agent", "rag", "full"], default="agent")
ap.add_argument("--file", default="questions.jsonl")
args = ap.parse_args()
agent = CampusAgent(Retriever.build())


def work(q: dict) -> dict:
    r = agent.ask(q["question"], system=args.system)
    cited = any(is_gold(s, q["gold"]) for s in r["sources"].values())
    return {**r, "passed": cited if q["gold"] else r["status"] == "not_found"}


rows = run_and_save(f"answers-{args.system}.jsonl", read_jsonl(args.file), work)
yes, no = [r for r in rows if r["gold"]], [r for r in rows if not r["gold"]]
print(f"\nsystem: {args.system}")
print("cites a correct passage:   ", share(sum(r["passed"] for r in yes), len(yes)))
print("declines when it should:   ", share(sum(r["passed"] for r in no), len(no)))
print("declines when it shouldn't:", share(sum(r.get("status") == "not_found" for r in yes), len(yes)))
print("claims removed by checks:  ", sum(len(r.get("dropped", [])) for r in rows))
print_cost(rows)
