"""The shape of an answer. The model fills this in through the submit tool, so
code can check every claim instead of parsing free text."""
from datetime import date, timedelta
from typing import Literal

from pydantic import BaseModel, Field


class Deadline(BaseModel):
    """The model supplies the parts; code does the arithmetic."""

    start_date: date = Field(description="The date the user gave that the rule counts from")
    days: int = Field(ge=0, le=3650, description="Number of days in the rule; 24 hours = 1")
    direction: Literal["after", "before"]

    @property
    def due(self) -> date:
        step = timedelta(days=self.days)
        return self.start_date + step if self.direction == "after" else self.start_date - step


class Item(BaseModel):
    kind: Literal["fact", "step", "conflict"] = Field(
        description="step = something the user must do; conflict = two sources disagree"
    )
    text: str = Field(
        description="One claim from this passage only, in the user's language. "
        "Do not compare it with another source."
    )
    source: int = Field(description="The number of the [S#] passage that proves the claim")
    quote: str = Field(description="The exact words in that passage, copied unchanged")
    deadline: Deadline | None = None


class Submission(BaseModel):
    """Finish by submitting the answer."""

    status: Literal["answered", "need_info", "not_found"]
    question: str = Field("", description="For need_info: the one question to ask the user")
    items: list[Item] = Field(default_factory=list, description="In the order to do them")
    not_covered: str = Field("", description="What the user asked that no source answers")


class Verdict(BaseModel):
    item: int
    supported: bool
    relevant: bool
    reason: str = ""


class Verdicts(BaseModel):
    """Say for each claim whether its passage supports it."""

    verdicts: list[Verdict]
