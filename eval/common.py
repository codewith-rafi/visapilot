"""Shared by the evaluation scripts. Importing it puts the project on sys.path."""
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
RESULTS = HERE / "results"


def read_jsonl(name: str) -> list[dict]:
    lines = (HERE / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def is_gold(chunk: dict, gold: list[dict]) -> bool:
    """Right document, and the passage contains a key phrase."""
    return any(chunk["doc"] == g["doc"] and g["contains"] in chunk["text"] for g in gold)


def share(hits: int, n: int) -> str:
    """hits/n with a 95% Wilson interval, because small test sets are uncertain."""
    if not n:
        return "n/a"
    p, z = hits / n, 1.96
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return f"{hits}/{n} = {p:.0%} [{max(0, mid - half):.0%}-{min(1, mid + half):.0%}]"


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)]


def run_and_save(name: str, rows: list[dict], work) -> list[dict]:
    """Save after every row, so an API error does not lose the whole run."""
    RESULTS.mkdir(exist_ok=True)
    done = []
    with (RESULTS / name).open("w", encoding="utf-8") as f:
        for row in rows:
            try:
                out = {**row, **work(row)}
            except Exception as e:  # noqa: BLE001 - an error counts as a failure, not a crash
                out = {**row, "error": f"{type(e).__name__}: {e}", "passed": False}
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            done.append(out)
            print(row["id"], out.get("error") or ("pass" if out["passed"] else "FAIL"))
    return done


def print_cost(rows: list[dict]) -> None:
    ok = [r for r in rows if "error" not in r]
    if ok:
        secs = [r["seconds"] for r in ok]
        print(f"latency p50 {percentile(secs, .5):.1f} s, p95 {percentile(secs, .95):.1f} s")
        print(f"tokens per question: {sum(r['tokens_in'] + r['tokens_out'] for r in ok) // len(ok)}")
    print(f"errors: {len(rows) - len(ok)}")
