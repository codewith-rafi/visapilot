"""Let the LLM write one Chinese and one English search for every question, once.

python eval/make_queries.py [questions.jsonl]

The model sees only the question, never the documents. The searches are saved, so
every retrieval method is compared on the same input."""
import json
import sys

from common import HERE, read_jsonl

from campusguide.agent import make_llm
from campusguide.tools import SearchPolicy

path = HERE / "queries.json"
queries = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
llm = make_llm().bind_tools([SearchPolicy], tool_choice="SearchPolicy")
for q in read_jsonl(sys.argv[1] if len(sys.argv) > 1 else "questions.jsonl"):
    if q["question"] not in queries:
        call = llm.invoke(f"Search for the rule that answers this: {q['question']}").tool_calls[0]
        a = SearchPolicy(**call["args"])
        queries[q["question"]] = [a.query_zh, a.query_en]
        path.write_text(json.dumps(queries, ensure_ascii=False, indent=1), encoding="utf-8")
        print(q["id"], *queries[q["question"]], sep=" | ")
