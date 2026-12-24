import re
import sys
import zlib
from datetime import date
from pathlib import Path

import numpy as np
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "eval")]
from common import is_gold, read_jsonl
from run_scenarios import score

from campusguide.agent import CampusAgent
from campusguide.ingest import load_chunks, pack
from campusguide.retrieval import (
    BM25Index,
    Retriever,
    VectorIndex,
    estimate_tokens,
    rrf,
    tokenize,
    windows,
)
from campusguide.schema import Deadline
from campusguide.verify import chinese_number, day_counts, user_gave

CHUNKS = load_chunks()
QUOTE = "应当经所在学校同意后"


class FakeLLM:
    """Plays back scripted replies, so the graph is tested without an API."""

    def __init__(self, *replies):
        self.replies, self.seen, self.bound = list(replies), [], None

    def bind_tools(self, tools, tool_choice=None):
        self.bound = [t.__name__ for t in tools]
        return self

    def invoke(self, messages):
        self.seen.append((list(messages), self.bound))
        return self.replies.pop(0)


# New messages each time, because LangGraph matches messages by id.
def call(name, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": "1"}])


def search():
    return call("SearchPolicy", query_zh="居留证件 加注 校外 实习", query_en="off-campus internship")


def item(**kw):
    return {"kind": "step", "text": "Get consent.", "source": 1, "quote": QUOTE, **kw}


def submit(*items, status="answered", **kw):
    return call("Submission", status=status, items=list(items), **kw)


def verdict(*supported, relevant=True):
    return call("Verdicts", verdicts=[
        {"item": i, "supported": s, "relevant": relevant, "reason": "" if s else "wrong"}
        for i, s in enumerate(supported)
    ])


def agent(*replies, **kw):
    return CampusAgent(Retriever(CHUNKS, BM25Index(CHUNKS), None), FakeLLM(*replies), **kw)


# --- documents and search ----------------------------------------------------

@pytest.mark.parametrize("doc,count", [
    ("exit_entry_law", 93), ("entry_exit_regulations", 39),
    ("international_student_measures", 48), ("csc_annual_review", 10),
])
def test_every_article_is_indexed(doc, count):
    assert len({c.locator for c in CHUNKS if c.doc == doc}) == count


def test_chunks_are_clean():
    assert len({c.id for c in CHUNKS}) == len(CHUNKS)
    assert not [c.id for c in CHUNKS if re.search(r"textcircled|<u>|!\[|^##", c.text)]
    assert not [c.id for c in CHUNKS if c.kind == "law" and re.search(r"第.节 ?\S+$", c.text)]


def test_handbook_translations_stay_together():
    c = next(c for c in CHUNKS if "至少提前30天" in c.text)
    assert "within 30 days before expiration" in c.text


def test_pack_keeps_everything_in_order():
    assert pack(["a" * 5, "b" * 5, "c" * 5], limit=11) == ["aaaaa\nbbbbb", "ccccc"]


def test_windows_fit_the_model_and_lose_nothing():
    for c in CHUNKS:
        w = windows(c, 128)
        assert max(map(estimate_tokens, w)) <= 128
        body = "".join(x.split("\n", 1)[1] for x in w)
        assert re.sub(r"\s", "", body) == re.sub(r"\s", "", c.text)


def test_rrf_prefers_items_found_by_both():
    assert rrf([[1, 2], [3, 2]])[0] == 2


def test_vector_index_returns_whole_chunks_and_reopens(tmp_path, monkeypatch):
    import fastembed
    import qdrant_client  # noqa: F401 - reads fastembed when it is imported

    class WordVectors:
        def __init__(self, name): ...

        @classmethod
        def list_supported_models(cls):  # Qdrant asks for this
            return [{"model": "words", "dim": 1024}]

        def embed(self, texts):
            for t in texts:
                v = np.zeros(1024)
                for w in tokenize(t):
                    v[zlib.crc32(w.encode()) % 1024] += 1
                yield v

    monkeypatch.setattr(fastembed, "TextEmbedding", WordVectors)
    first = VectorIndex(CHUNKS, path=tmp_path)
    hits = first.search("校外实习 居留证件加注", 5)
    assert "第二十二条" in [CHUNKS[i].locator for i in hits] and len(set(hits)) == 5
    first.client.close()
    again = VectorIndex(CHUNKS, path=tmp_path)
    assert again.search("校外实习 居留证件加注", 5) == hits
    again.client.close()


# --- dates and rules ---------------------------------------------------------

def test_deadline_arithmetic():
    d = Deadline(start_date="2027-06-30", days=30, direction="before")
    assert d.due == date(2027, 5, 31)


def test_numbers():
    assert [chinese_number(x) for x in ("十", "三十", "二十四", "一百八十")] == [10, 30, 24, 180]
    assert day_counts("自入境之日起三十日内") == {30}
    assert day_counts("入住后二十四小时内") == {1}
    assert day_counts("within 30 days, or two weeks; 2 weeks") == {30, 14}


@pytest.mark.parametrize("text", [
    "expires on 15 July 2027", "July 15th, 2027", "on the 15th of July", "2027-07-15", "15/7/2027",
    "7/15/2027", "2027年7月15日到期", "7月15日", "it ends today", "今天到期",
])
def test_date_the_user_gave(text):
    assert user_gave(date(2027, 7, 15), text, today=date(2027, 7, 15))


@pytest.mark.parametrize("text", [
    "I changed my passport", "15 July 2026", "born last month", "15 June 2027", "2027年7月5日",
])
def test_date_the_user_did_not_give(text):
    assert not user_gave(date(2027, 7, 15), text, today=date(2027, 7, 15))


def test_dates_in_all_scenarios_are_recognised():
    for s in read_jsonl("scenarios.jsonl"):
        for d in s["deadlines"]:
            assert user_gave(date.fromisoformat(d["start"]), s["question"]), s


# --- the agent ---------------------------------------------------------------

def test_answer_with_proof():
    r = agent(search(), submit(item()), verdict(True)).ask("internship?")
    assert r["status"] == "answered" and r["sources"][1]["locator"] == "第二十二条"
    assert [t["node"] for t in r["trace"]] == ["research", "tools", "research", "verify"]


@pytest.mark.parametrize("bad", [
    {"source": 99},
    {"quote": "学生可以自由工作，没有限制"},
    {"deadline": {"start_date": "2027-04-01", "days": 7, "direction": "before"}},
])
def test_rules_catch_false_proof(bad):
    r = agent(search(), submit(item(**bad)), submit(item(**bad))).ask("internship?")
    assert r["status"] == "not_found" and r["items"] == [] and len(r["dropped"]) == 1


def test_judge_sends_claim_back_once_then_drops_only_that_claim():
    a = agent(search(), submit(item(), item(text="Work freely.")), verdict(True, False),
              submit(item(), item(text="Work freely.")), verdict(True, False))
    r = a.ask("internship?")
    assert [i["text"] for i in r["items"]] == ["Get consent."]
    assert r["dropped"][0]["problem"] == "wrong"


def test_true_but_off_topic_claims_become_not_found():
    a = agent(search(), submit(item()), verdict(True, relevant=False),
              submit(item()), verdict(True, relevant=False))
    r = a.ask("Can I intern at two companies at once?")
    assert r["status"] == "not_found" and not r["items"]
    assert "two companies" in a.llm.seen[2][0][-1].content  # the judge sees the question


def test_invented_start_date_is_rejected():
    renew = item(quote="有效期限届满三十日前",
                 deadline={"start_date": "2027-06-30", "days": 30, "direction": "before"})
    read = {"law": "exit_entry_law", "article": "第三十二条"}
    a = agent(call("ReadArticle", **read), submit(renew), submit(renew))
    r = a.ask("My permit expires soon. When must I renew?")
    assert r["status"] == "not_found" and "never gave the date" in r["dropped"][0]["problem"]


def test_repair_can_succeed():
    r = agent(search(), submit(item(source=99)), submit(item()), verdict(True)).ask("x?")
    assert r["status"] == "answered" and not r["dropped"]


def test_missing_verdict_is_not_a_pass():
    a = agent(search(), submit(item()), AIMessage("fine"), submit(item()), AIMessage("fine"))
    assert a.ask("x?")["status"] == "not_found"


def test_not_found_without_a_search_is_sent_back():
    a = agent(submit(status="not_found"), search(), submit(status="not_found"))
    assert a.ask("x?")["status"] == "not_found" and len(a.llm.seen) == 3


def test_follow_up_keeps_the_context():
    law = next(c for c in CHUNKS if c.doc == "exit_entry_law" and c.locator == "第三十二条")
    a = agent(
        submit(status="need_info", question="When does it expire?"),
        call("ReadArticle", law="exit_entry_law", article="第三十二条"),
        submit(item(quote="有效期限届满三十日前",
                    deadline={"start_date": "2027-06-30", "days": 30, "direction": "before"})),
        verdict(True),
    )
    first = a.ask("When must I renew?")
    assert first["status"] == "need_info" and first["question"]
    second = a.ask("30 June 2027", first["thread_id"])
    assert second["items"][0]["due"] == "2027-05-31"
    assert second["sources"][1]["id"] == law.id
    said = [m.content for m in a.llm.seen[1][0] if isinstance(m, HumanMessage)]
    assert said == ["When must I renew?", "30 June 2027"]


def test_threads_do_not_mix():
    a = agent(search(), submit(item()), verdict(True), submit(status="need_info", question="?"))
    a.ask("one?", "a")
    a.ask("two?", "b")
    assert len(a.llm.seen[-1][0]) == 2  # only the system prompt and the new question


def test_step_limit_leaves_only_submit_and_cannot_loop():
    a = agent(*[search() for _ in range(9)], max_steps=2)
    assert a.ask("x?")["status"] == "not_found"
    bound = [b for _, b in a.llm.seen]
    assert "SearchPolicy" in bound[1] and all(b == ["Submission"] for b in bound[2:])
    assert len(bound) == 4


def test_every_tool_call_gets_a_reply():
    broken = AIMessage("", invalid_tool_calls=[
        {"name": "SearchPolicy", "args": "{bad", "id": "7", "error": "json"}])
    a = agent(broken, call("SearchPolicy", query_zh=None), search(), submit(item()), verdict(True))
    assert a.ask("x?")["status"] == "answered"
    messages = a.llm.seen[3][0]
    asked = [c["id"] for m in messages if isinstance(m, AIMessage)
             for c in [*m.tool_calls, *m.invalid_tool_calls]]
    assert asked == [m.tool_call_id for m in messages if isinstance(m, ToolMessage)]


@pytest.mark.parametrize("system,count", [("rag", 5), ("full", len(CHUNKS))])
def test_baselines_get_passages_and_no_search(system, count):
    a = agent(submit(status="not_found"))
    a.ask("校外实习", system=system)
    messages, bound = a.llm.seen[0]
    assert messages[-1].content.count("\n[S") == count and bound == ["Submission"]


# --- evaluation files --------------------------------------------------------

def test_gold_exists():
    for q in read_jsonl("questions.jsonl"):
        assert not q["gold"] or any(is_gold(c.to_dict(), q["gold"]) for c in CHUNKS), q
    for c in read_jsonl("claims.jsonl"):
        assert any(is_gold(x.to_dict(), [c]) for x in CHUNKS), c


def test_scenarios_are_consistent():
    articles = {f"{c.doc}|{c.locator}" for c in CHUNKS}
    for s in read_jsonl("scenarios.jsonl"):
        assert set(s["cites"]) <= articles
        for d in s["deadlines"]:
            got = Deadline(start_date=d["start"], days=d["days"], direction=d["direction"]).due
            assert got.isoformat() == d["due"], s


def test_scenario_score_needs_exact_dates():
    case = {"status": "answered", "deadlines": [{"due": "2027-05-31"}], "cites": []}
    result = {"status": "answered", "items": [{"due": "2027-05-30"}], "sources": {}}
    assert not score(case, result)["passed"]


# --- the service -------------------------------------------------------------

def test_api(monkeypatch, tmp_path):
    from fastapi.testclient import TestClient
    from openai import OpenAIError

    from campusguide import api

    a = agent(search(), submit(item()), verdict(True))
    monkeypatch.setattr(api, "CampusAgent", lambda _: a)
    monkeypatch.setattr(api.Retriever, "build", lambda: None)
    monkeypatch.setattr(api.config, "TRACE_FILE", tmp_path / "traces.jsonl")
    with TestClient(api.app) as client:
        body = client.post("/ask", json={"question": "Can I intern?"}).json()
        assert body["sources"]["1"]["url"].startswith("https://www.nia.gov.cn")
        assert client.post("/ask", json={"question": ""}).status_code == 422
        assert client.get("/").status_code == 200

        def fail(*_):
            raise OpenAIError("down")

        monkeypatch.setattr(a, "ask", fail)
        assert client.post("/ask", json={"question": "hello"}).status_code == 502
    log = (tmp_path / "traces.jsonl").read_text(encoding="utf-8")
    assert '"node": "verify"' in log and "Can I intern?" not in log
