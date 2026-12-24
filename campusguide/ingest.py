"""Turn the source documents into chunks.

Laws are split by article (第X条), because an article is the unit people cite.
The handbook has no articles. Its paragraphs are packed page by page, and each
Chinese paragraph stays with the English translation that follows it.
"""
import re
from dataclasses import asdict, dataclass
from pathlib import Path

from .config import CORPUS_DIR

MAX_CHARS = 700
ARTICLE = re.compile(r"^(第[一二三四五六七八九十百]+条)\s*", re.MULTILINE)
HEADING = re.compile(r"^(##.*|\s*第[一二三四五六七八九十]+[章节]\s.*)$", re.MULTILINE)
PAGE = re.compile(r"<!-- page (\d+) -->")


@dataclass
class Chunk:
    id: str
    doc: str
    title: str
    locator: str  # "第二十二条" or "p.9"
    url: str
    kind: str  # "law" or "handbook"; a law outranks the handbook
    effective: str
    text: str

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def heading(self) -> str:
        return f"{self.title} {self.locator}"

    @property
    def search_text(self) -> str:
        """The title gives a short article the context it lacks on its own."""
        return f"{self.heading}\n{self.text}"


def read_document(path: Path) -> tuple[dict, str]:
    _, header, body = path.read_text(encoding="utf-8").split("---\n", 2)
    meta = dict(line.split(": ", 1) for line in header.strip().splitlines())
    return meta, body.strip()


def is_chinese(text: str) -> bool:
    return len(re.findall(r"[\u4e00-\u9fff]", text)) * 3 > len(re.findall(r"[A-Za-z]", text))


def paragraphs_of(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


def split_long(text: str, limit: int = MAX_CHARS) -> list[str]:
    """Split at sentence ends only when a paragraph is over the limit."""
    if len(text) <= limit:
        return [text]
    return pack([s for s in re.split(r"(?<=[。;；])|(?<=\. )", text) if s.strip()], limit, "")


def pack(parts: list[str], limit: int = MAX_CHARS, joiner: str = "\n") -> list[str]:
    """Join neighbouring parts until the next one would pass the limit."""
    out, current = [], ""
    for p in parts:
        if current and len(current) + len(p) > limit:
            out.append(current)
            current = p
        else:
            current = f"{current}{joiner}{p}" if current else p
    return [*out, current] if current else out


def pair_translations(paragraphs: list[str]) -> list[str]:
    """Attach each English paragraph to the Chinese one before it."""
    out: list[str] = []
    for p in paragraphs:
        if out and not is_chinese(p) and len(out[-1]) + len(p) <= 2 * MAX_CHARS:
            out[-1] += "\n" + p
        else:
            out.append(p)
    return out


def split_law(body: str) -> list[tuple[str, str]]:
    parts = ARTICLE.split(HEADING.sub("", body))[1:]  # [name, text, name, text, ...]
    return [
        (name, piece)
        for name, text in zip(parts[::2], parts[1::2])
        for piece in pack([s for p in paragraphs_of(text) for s in split_long(p)])
    ]


def split_handbook(body: str) -> list[tuple[str, str]]:
    parts = PAGE.split(body)[1:]
    return [
        (f"p.{page}", piece)
        for page, text in zip(parts[::2], parts[1::2])
        for piece in pack(pair_translations(paragraphs_of(text.replace("## ", ""))))
    ]


def load_chunks(corpus_dir: Path = CORPUS_DIR) -> list[Chunk]:
    chunks = []
    for path in sorted(corpus_dir.glob("*.md")):
        meta, body = read_document(path)
        split = split_law if meta["kind"] == "law" else split_handbook
        for i, (locator, text) in enumerate(split(body)):
            chunks.append(Chunk(
                f"{path.stem}#{i}", path.stem, meta["title"], locator, meta["url"],
                meta["kind"], meta["effective"], text,
            ))
    return chunks
