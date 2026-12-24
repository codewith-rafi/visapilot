"""FastAPI service. Run: uvicorn campusguide.api:app"""
import json
import threading
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from openai import OpenAIError
from pydantic import BaseModel, Field

from . import config
from .agent import CampusAgent
from .retrieval import Retriever

trace_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Built once at start-up: local Qdrant allows only one client per folder.
    app.state.agent = CampusAgent(Retriever.build())
    yield


app = FastAPI(title="CampusGuide", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(min_length=2, max_length=1000)
    thread_id: str | None = Field(None, max_length=64)


@app.get("/")
def home():
    return FileResponse(config.ROOT / "web" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/ask")
def ask(body: Question, request: Request):
    try:
        result = request.app.state.agent.ask(body.question, body.thread_id)
    except OpenAIError as e:
        raise HTTPException(502, f"The language model failed: {type(e).__name__}") from e
    log = {k: result[k] for k in ("status", "seconds", "tokens_in", "tokens_out", "trace")}
    with trace_lock, config.TRACE_FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(log, ensure_ascii=False) + "\n")  # search terms, not the question
    return result
