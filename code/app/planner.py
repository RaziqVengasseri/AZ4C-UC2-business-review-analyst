"""Plan: which specialists run, in what order, and the tool calls each must make.

The plan is built by code from the gate's QuestionFrame. Mapping a kind of question to the
tools that answer it is fixed knowledge, so code does it the same way every time and tests can
check it. The model's judgement is used where language is involved: reading the question (gate),
choosing and calling tools inside each specialist, and writing the answer.

The first call of the first step always answers the question directly (the "headline"):
the answer's amount and main figures come from it.
"""
from . import evidence, periods
from .schemas import Plan, QuestionFrame, Step, ToolCall

SPECIALIST_TOOLS = {
    "metrics": ["get_metric", "rank", "compare_periods", "revenue_against_target", "promotion_cost",
                "find_product", "find_promotions"],
    "variance": ["margin_bridge", "revenue_bridge", "compare_periods", "get_metric"],
    "evidence": ["check_manager_note", "promotion_brief", "find_promotions", "read_document", "get_metric"],
}
SLICES = ("region", "channel", "category", "brand", "product", "customer")


def make_plan(frame: QuestionFrame, found: list[periods.Period]) -> Plan:
    f = frame
    slice_ = {d: getattr(f, d) for d in SLICES if getattr(f, d)}
    measures = f.measures or ["net_revenue"]
    m = measures[0]
    ordered = sorted(found, key=lambda p: p.start, reverse=True)  # latest period first
    texts = [_text(p) for p in ordered]
    period = texts[0] if texts else None
    comparison = f.comparison if f.comparison in ("previous", "year_on_year", "explicit") else "previous"
    if len(texts) >= 2 and comparison != "year_on_year":
        comparison = "explicit"  # two named periods: compare them with each other
    if comparison == "explicit" and len(texts) < 2:
        comparison = "previous"
    base = texts[1] if comparison == "explicit" else None
    steps: list[Step] = []

    if f.intent == "value" and f.share_of_total and slice_:
        # "What share of net revenue came from Modern Trade?": the whole, broken down by channel, gives the share
        dim = next(iter(slice_))
        rest = {k: v for k, v in slice_.items() if k != dim}
        steps.append(Step(specialist="metrics", task=f"Find {slice_[dim]}'s share of {m} for {period}.",
                          tool_calls=[ToolCall(tool="get_metric", measure=m, period=period, group_by=dim, **rest)]))
    elif f.intent == "value":
        calls = [ToolCall(tool="get_metric", measure=measure, period=text, group_by=f.group_by, **slice_)
                 for text in texts for measure in measures]
        steps.append(Step(specialist="metrics", task=f"Report {', '.join(measures)} for {', '.join(texts)}.",
                          tool_calls=calls))
    elif f.intent == "ranking" and f.comparison in ("previous", "year_on_year", "explicit"):
        by = f.group_by or "region"  # "which region's margin fell the most": rank the changes
        falls = f.lowest or f.claimed_direction == "down"
        steps.append(Step(specialist="metrics", task=f"Rank each {by} by its change in {m} to {period}; name the "
                                                     f"{'biggest fall' if falls else 'biggest rise'}.",
                          tool_calls=[ToolCall(tool="compare_periods", measure=m, period=period, comparison=comparison,
                                               base_period=base, group_by=by, lowest=falls or None, **slice_)]))
    elif f.intent == "ranking":
        by = f.group_by or "region"
        order = "lowest" if f.lowest else "highest"
        steps.append(Step(specialist="metrics", task=f"Rank each {by} by {m} for {period}; name the {order}.",
                          tool_calls=[ToolCall(tool="rank", measure=m, period=period, by=by, lowest=f.lowest or None,
                                               **slice_)]))
    elif f.intent == "comparison":
        steps.append(Step(specialist="metrics", task=f"Compare {m} in {period} with the base period.",
                          tool_calls=[ToolCall(tool="compare_periods", measure=m, period=period,
                                               comparison=comparison, base_period=base, **slice_)]))
    elif f.intent == "target":
        steps.append(Step(specialist="metrics", task=f"Compare net revenue with target for {period}.",
                          tool_calls=[ToolCall(tool="revenue_against_target", period=period, region=f.region)]))
    elif f.intent == "promotion":
        steps.append(Step(specialist="metrics", task="Work out the promotion cost (M8).",
                          tool_calls=[ToolCall(tool="promotion_cost", promo_id=f.promo_id, region=f.region,
                                               period=period)]))
        if f.promo_id:
            steps.append(Step(specialist="evidence", task=f"Read the brief of {f.promo_id} next to its cost.",
                              tool_calls=[ToolCall(tool="promotion_brief", promo_id=f.promo_id)]))
    elif f.intent == "explain_change":
        steps.append(Step(specialist="metrics", task=f"Compare {m} in {period} with the base period.",
                          tool_calls=[ToolCall(tool="compare_periods", measure=m, period=period,
                                               comparison=comparison, base_period=base, **slice_)]))
        bridge = {"gross_margin_pct": "margin_bridge", "net_revenue": "revenue_bridge"}.get(m)
        if bridge:
            steps.append(Step(specialist="variance", task=f"Explain the change in {m} with the bridge.",
                              tool_calls=[ToolCall(tool=bridge, period=period, comparison=comparison,
                                                   base_period=base, **slice_)]))
        steps += _evidence_steps(f, ordered[0])
    elif f.intent == "note_check":
        steps += _evidence_steps(f, ordered[0], every_region=True)
        steps.append(Step(specialist="metrics", task=f"Report {m} for {period}.",
                          tool_calls=[ToolCall(tool="get_metric", measure=m, period=period, **slice_)]))
    return Plan(steps=steps)


def _evidence_steps(f: QuestionFrame, p: periods.Period, every_region: bool = False) -> list[Step]:
    """Notes are monthly and per region: check the note(s) and the brief of any promotion running."""
    if p.kind != "month" or (not f.region and not every_region):
        return []
    regions = [f.region] if f.region else ["North", "South", "East", "West", "Central"]
    calls = [ToolCall(tool="check_manager_note", region=r, month=p.label) for r in regions]
    calls += [ToolCall(tool="promotion_brief", promo_id=x["promo_id"])
              for x in evidence.promotions_in(f.region, p.start, p.end)]
    return [Step(specialist="evidence", task=f"Check the managers' notes for {p.label} against the data.",
                 tool_calls=calls)]


def _text(p: periods.Period) -> str:
    """A period as text the tools read back exactly ("Q1 FY27", "August 2026", "2026-04..2026-06")."""
    if p.kind == "month":
        return p.label
    if p.kind in ("quarter", "half", "fy"):
        return p.label.split(" (")[0]
    return f"{p.start}..{p.end}"


def steps_by_specialist(plan: Plan) -> dict[str, Step]:
    """One step per specialist (calls of repeated specialists are merged), in plan order."""
    merged: dict[str, Step] = {}
    for step in plan.steps:
        if step.specialist in merged:
            merged[step.specialist].tool_calls += step.tool_calls
            merged[step.specialist].task += " " + step.task
        else:
            merged[step.specialist] = step.model_copy(deep=True)
    return merged
