"""The shapes passed between the graph's nodes. The models fill QuestionFrame and Plan through
structured output; code checks them before anything runs."""
from typing import Literal

from pydantic import BaseModel, Field

Intent = Literal["value", "ranking", "comparison", "target", "promotion", "explain_change", "note_check",
                 "write_request"]
Specialist = Literal["metrics", "variance", "evidence"]
GroupBy = Literal["region", "channel", "category", "brand", "product", "customer", "month"]


class QuestionFrame(BaseModel):
    """The gate's reading of a question. It describes the question and never answers it.
    Fields are forgiving on purpose (a missing intent, a group_by we don't hold): a strict schema made the
    provider reject the whole reply; code checks and fills these fields in gate.decide() instead."""
    intent: Intent | None = Field(None, description="value: one number; ranking: which is highest/lowest; comparison: a change "
                                       "between periods; target: against target; promotion: a promotion's cost or "
                                       "effect; explain_change: why something changed; note_check: does a manager's "
                                       "note match the data; write_request: asks to change data")
    measures: list[str] = Field(default_factory=list, description="measure names from the list, e.g. net_revenue")
    periods: list[str] = Field(default_factory=list, description='periods as written, normalised: "August 2026", '
                                                                 '"September" (no year), "Q1 FY27", "FY26", '
                                                                 '"2026-04..2026-06"; most recent first')
    comparison: Literal["none", "previous", "year_on_year", "explicit", "target"] = "none"
    region: str | None = None
    channel: str | None = None
    category: str | None = None
    brand: str | None = None
    product: str | None = None
    customer: str | None = None
    promo_id: str | None = Field(None, description="e.g. PR-11, when a promotion is named")
    group_by: str | None = Field(None, description="the dimension to rank or break down by: region, channel, "
                                                   "category, brand, product, customer, month, or what the question names")
    lowest: bool = Field(False, description="true if it asks for the lowest, least, worst or smallest")
    share_of_total: bool = Field(False, description="true if it asks what share (%) of a total one part had")
    claimed_direction: Literal["up", "down"] | None = Field(
        None, description='"down" if the question says something fell (e.g. "why did margin drop"), "up" if it says it rose')
    write_request: bool = Field(False, description="true if it asks to change, set, update or delete any data or target")
    not_held: list[str] = Field(default_factory=list, description="data the question needs that the not-held list names")
    ambiguous: bool = Field(False, description="true only if the period or the measure cannot be pinned down")
    ambiguity: str | bool | None = Field(None, description="what is unclear, when ambiguous (a short text)")


class ToolCall(BaseModel):
    """One tool call in a plan. Fill only the arguments the tool takes."""
    tool: str = Field(description="tool name")
    measure: str | None = None
    period: str | None = None
    base_period: str | None = None
    comparison: Literal["previous", "year_on_year", "explicit"] | None = None
    region: str | None = None
    channel: str | None = None
    category: str | None = None
    brand: str | None = None
    product: str | None = None
    customer: str | None = None
    group_by: GroupBy | None = None
    by: GroupBy | None = None
    top: int | None = None
    lowest: bool | None = None
    promo_id: str | None = None
    month: str | None = None
    doc_id: str | None = None
    text: str | None = None

    def args(self) -> dict:
        return {k: v for k, v in self.model_dump(exclude={"tool"}).items() if v is not None}


class Step(BaseModel):
    specialist: Specialist
    task: str = Field(description="what this specialist must find out, in one sentence")
    tool_calls: list[ToolCall] = Field(default_factory=list, description="the calls it should start with")


class Plan(BaseModel):
    """Which specialists run, in order. The first call of the first step answers the question directly."""
    steps: list[Step]
