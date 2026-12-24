"""All settings in one place. Values come from environment variables or .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

CORPUS_DIR = ROOT / "data" / "corpus"
INDEX_DIR = ROOT / "data" / "index"
TRACE_FILE = ROOT / "data" / "traces.jsonl"

# Any OpenAI-compatible chat API that supports tool calling works here.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "")

# Runs on the CPU through ONNX. Must be a model that fastembed supports.
# Cut-off in tokens: 128 for the default model, 512 for multilingual-e5-large.
EMBED_TOKENS = int(os.getenv("EMBED_TOKENS", "128"))
EMBED_MODEL = os.getenv(
    "EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)

TOP_K = int(os.getenv("TOP_K", "5"))
MAX_STEPS = int(os.getenv("MAX_STEPS", "6"))
