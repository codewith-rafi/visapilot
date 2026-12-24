"""The tools the model can call. Only their names, arguments and descriptions
reach the model; agent.py runs them, because it numbers the sources."""
from typing import Literal

from pydantic import BaseModel, Field

from .schema import Submission

LawId = Literal[
    "exit_entry_law", "entry_exit_regulations", "international_student_measures",
    "csc_annual_review",
]


class SearchPolicy(BaseModel):
    """Search the university handbook and Chinese laws on international students.
    The laws are in Chinese only, so give the same search in both languages.
    Search one topic per call."""

    query_zh: str = Field(description="Formal Chinese terms, e.g. 居留证件 加注 校外实习")
    query_en: str


class ReadArticle(BaseModel):
    """Read one article of a law in full, e.g. when another article refers to it."""

    law: LawId
    article: str = Field(description="For example 第二十二条")


RESEARCH_TOOLS = [SearchPolicy, ReadArticle]
SUBMIT = Submission
