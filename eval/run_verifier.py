"""How good is the model that checks the claims? Needs an LLM key.

python eval/run_verifier.py

eval/claims.jsonl holds true claims and claims with one deliberate mistake."""
from common import is_gold, read_jsonl, run_and_save, share

from campusguide.agent import make_llm
from campusguide.ingest import load_chunks
from campusguide.schema import Item
from campusguide.verify import judge

chunks, llm = [c.to_dict() for c in load_chunks()], make_llm()


def work(row: dict) -> dict:
    source = next(c for c in chunks if is_gold(c, [row]))
    item = Item(kind="fact", text=row["claim"], source=1, quote=row["contains"])
    problems, _ = judge(llm, [item], {1: source})
    return {"accepted": not problems, "reason": problems.get(0, ""),
            "passed": row["supported"] == (not problems)}


rows = run_and_save("verifier.jsonl", read_jsonl("claims.jsonl"), work)
bad, good = [r for r in rows if not r["supported"]], [r for r in rows if r["supported"]]
print("\nwrong claims caught:   ", share(sum(r["passed"] for r in bad), len(bad)))
print("true claims let through:", share(sum(r["passed"] for r in good), len(good)))
