"""Test the action plans: right dates, right articles, right status.

python eval/run_scenarios.py --system agent|rag|full [--file scenarios.jsonl]

A scenario passes only if the set of due dates is exactly right, every required
article is cited, and the status is right."""
import argparse

from common import print_cost, read_jsonl, run_and_save, share

from campusguide.agent import CampusAgent
from campusguide.retrieval import Retriever


def score(case: dict, r: dict) -> dict:
    due = {i["due"] for i in r["items"] if i["due"]}
    cited = {f"{s['doc']}|{s['locator']}" for s in r["sources"].values()}
    checks = {
        "status_ok": r["status"] == case["status"],
        "dates_ok": due == {d["due"] for d in case["deadlines"]},
        "cites_ok": set(case["cites"]) <= cited,
    }
    return {**checks, "passed": all(checks.values())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=["agent", "rag", "full"], default="agent")
    ap.add_argument("--file", default="scenarios.jsonl")
    args = ap.parse_args()
    agent = CampusAgent(Retriever.build())

    def work(case: dict) -> dict:
        r = agent.ask(case["question"], system=args.system)
        got = {**r, "got_status": r["status"], **score(case, r)}
        return {k: v for k, v in got.items() if k != "status"}

    rows = run_and_save(f"scenarios-{args.system}.jsonl", read_jsonl(args.file), work)
    print(f"\nsystem: {args.system}")
    for key in ("status_ok", "dates_ok", "cites_ok", "passed"):
        print(f"{key:10}", share(sum(bool(r.get(key)) for r in rows), len(rows)))
    print_cost(rows)
