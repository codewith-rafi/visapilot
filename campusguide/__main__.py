"""python -m campusguide "your question"            full agent (needs an LLM key)
python -m campusguide --search "your question"   search only (no key needed)"""
import sys

from .retrieval import Retriever

sys.stdout.reconfigure(encoding="utf-8")  # Windows consoles may default to another encoding
args = sys.argv[1:]
if not args:
    sys.exit(__doc__)
if args[0] == "--search":
    for c in Retriever.build().search([" ".join(args[1:])]):
        print(f"\n《{c.title}》{c.locator}\n{c.text}")
    sys.exit()

from .agent import CampusAgent

agent = CampusAgent(Retriever.build())
question, thread = " ".join(args), None
while question:
    r = agent.ask(question, thread)
    thread, question = r["thread_id"], ""
    for i, it in enumerate(r["items"], 1):
        due = f"  >> by {it['due']}" if it["due"] else ""
        print(f"{i}. [{it['kind']}] {it['text']} [S{it['source']}]{due}")
    for n, s in r["sources"].items():
        print(f"   [S{n}] 《{s['title']}》{s['locator']}  {s['url']}")
    if r["not_covered"]:
        print(f"Not in my documents: {r['not_covered']}")
    if r["status"] == "not_found":
        print("I found no rule on this. Please ask the International Students Office.")
    print(f"({r['seconds']} s, {r['tokens_in']} + {r['tokens_out']} tokens)")
    if r["status"] == "need_info":
        question = input(f"{r['question']}\n> ").strip()
