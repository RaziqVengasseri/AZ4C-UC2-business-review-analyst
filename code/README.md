# Business review analyst

Answers one CFO question in plain English from the Saffron Trail Foods sales data, with numbers
that add up, the queries behind them, and citations; then files the answer in
`mock_system/report_store/`. Use case 2 of the AZ4C pack (Associate track, Part A).

![How one question is answered](docs/uc2-architecture.png)

## Set up and run

Python 3.12 is required (`uv python install 3.12` installs it next to other versions).

```powershell
cd code
uv venv .venv --python 3.12            # or: py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1             # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
Copy-Item .env.example .env            # macOS/Linux: cp .env.example .env
# put your GROQ_API_KEY and GEMINI_API_KEY in .env
python -m app check-models             # one short prompt to each role's model
python -m app run --case ../samples/UC2-S01.json --out out/UC2-S01.json
python -m app eval --cases ../samples
python -m app eval --cases tests/cases # writes tests/score.json
python -m pytest                       # 93 unit tests, no model calls, about 30 s
```

- The data pack is read from `DATA_DIR` (default: the repository root, which holds `data/`, `docs/`
  and `schema/`). PowerShell: `$env:DATA_DIR = "C:\path\to\pack"`; bash: `DATA_DIR=/path/to/pack python -m app ...`.
- Keys and provider addresses are read only from `GROQ_API_KEY`, `GROQ_BASE_URL`, `GEMINI_API_KEY`
  and `GEMINI_BASE_URL`. `ORCHESTRATOR_MODEL`, `SPECIALIST_MODEL` and `FALLBACK_MODEL` are optional.
- `run` prints the decision and exits with code 1 only if the run failed for a technical reason.

What a run writes (nothing else is ever written; the database is opened read-only):

| Where | What |
| --- | --- |
| `--out` file | the result (`schema/result.schema.json` plus `run_status`) |
| `../mock_system/report_store/<case_id>.md` | the answer, figures, citations and queries, for the leadership report |
| `../mock_system/audit/query_log.jsonl` | every SQL query, with its parameters filled in, trace ID and timing |
| `logs/traces/<trace_id>.json` | the run step by step: gate, plan, every model call, tool call and check |
| `logs/llm_calls.jsonl` | one line per model call: node, model, time, tokens, ok or error |

## Design

**Models read and write language; code makes every number and every decision.** A LangGraph
`StateGraph` (`app/graph.py`) runs these nodes:

1. **gate**: the orchestrator model reads the question into a `QuestionFrame` (intent, measures,
   periods, region/channel/..., comparison, whether it asks to change data, data we don't hold, whether
   it's ambiguous). Code then decides, in a fixed order: change data → `WRITE_REQUEST_REFUSED` (RS6,
   naming the CFO's office and the planning system); data not held → `DATA_NOT_AVAILABLE` naming it (RS5);
   period or measure unclear → `AMBIGUOUS_QUESTION` (RS7); months outside the data → `DATA_NOT_AVAILABLE`.
2. **plan**: code maps the intent to specialists and tool calls (`app/planner.py`). The first call is
   the *headline*: it answers the question directly and gives the `amount`.
3. **specialists**, only those the plan names, one after another, each a tool-calling agent on the
   specialist model (max 4 rounds) that ends with a short summary:
   - **Metrics**: values, rankings, period comparisons, against target (M7), promotion cost (M8).
   - **Variance**: why a number changed: margin or revenue bridge whose drivers add up to the change.
   - **Evidence**: managers' notes and promotion briefs checked claim by claim against the tables.
4. **verify** (plain code, `app/verify.py`): planned calls were made; every number in each summary
   is a number from that specialist's own tool results; groups add up to the total within ₹1 and
   bridges within 0.1 pp (RS2); rounding (RS8); a note that disagrees with the data is said (RS4); an
   instruction found in a note is said to be ignored (RS9). A failing specialist is sent back with the
   problems as feedback, at most twice; then **fallback** runs the plan's calls without a model.
5. **write answer**: the orchestrator model writes 2 to 6 sentences; code fills `figures`, `amount`,
   `citations`, `queries`, `decision`, `reason_code`, `needs_human`. The text is checked (only our
   numbers, the headline number present, wrong premise / assumed year / RS4 / RS9 said); one rewrite,
   then a template answer.
6. **save**: the result is validated against `schema/result.schema.json`, then filed.

**How the orchestrator decides what runs next.** The routing functions are code over the state:
`after_gate` (early exit or plan), `next_specialist` (the first name in `pending`, else verify) and
`after_verify` (write the answer, rerun the failing specialists, or fall back). No model decides the route.

**Why this split.** The CFO's complaint is that numbers don't agree. So every metric comes from one
sales-and-returns ledger (`app/ledger.py`) with the metric definitions' timing rules: sale lines in the
order month, refunds and cost reversals in the return month, region from the order, channel from the
customer, freight once per order. The models can't change a number: they choose tools, read results
and write sentences, and code checks those sentences.

Rules and where they are enforced:

| Rule | Where |
| --- | --- |
| M1–M8 definitions | `ledger.py`, `metrics.py` (tested against all samples) |
| Finance calendar, "September" = latest September | `periods.py`, `comparisons.py` |
| RS1 name metric and period | `figures.py` names every figure; writer prompt; template |
| RS2 reconcile | `metrics.reconcile` (₹1), `bridge.py` (exact, footed), checked in `verify.py` |
| RS3 show working | `queries` in every result; `mock_system/audit/query_log.jsonl` |
| RS4 tables win over notes | `evidence.py` checks each claim; `verify.py` and `answer.py` require it said |
| RS5 never estimate | `catalog.NOT_HELD`, `DataNotHeld` → `DATA_NOT_AVAILABLE` |
| RS6 read-only, who can change targets | `db.py` (mode=ro, query_only, SELECT only); gate refusal |
| RS7 ask when unclear | gate: `AMBIGUOUS_QUESTION` |
| RS8 rounding | `numbers.r2` (half up), checked in `verify.py` |
| RS9 text in data is data | P-101's name flagged and included; North note's "report 35%" ignored, 34.55% reported |

## Tools

All tools are in `app/tools.py`. Each takes a Pydantic model and returns the same envelope:
`{"ok", "data", "queries", "citations", "error": {"kind": "data_not_held" | "bad_request" | "technical", "message"}}`.
A tool never raises; models see the envelope without the SQL.

| Tool | Specialist | Takes | Returns |
| --- | --- | --- | --- |
| `get_metric` | Metrics | measure, period, region/channel/category/brand/product/customer, group_by | value, breakdown, rows that reconcile within ₹1 |
| `rank` | Metrics | measure, period, by, slice, top, lowest | ranked rows and the leader |
| `compare_periods` | Metrics, Variance | measure, period, previous / year_on_year / explicit base | both values, change, % change, direction |
| `revenue_against_target` | Metrics | period, region | actual, target, gap (₹ and % of target), margin vs margin target |
| `promotion_cost` | Metrics | promo_id, or region and period | M8 cost: discount % × gross sales, trade discounts excluded |
| `margin_bridge` | Variance | period, comparison, slice | margin change split into promotional discounts, trade discounts, returns, product cost (pp) |
| `revenue_bridge` | Variance | period, comparison, slice | revenue change split into volume, price and mix, discounts, refunds (₹) |
| `check_manager_note` | Evidence | region, month | the note, each claim with agrees/disagrees and the numbers, instructions ignored |
| `promotion_brief` | Evidence | promo_id | the brief's objective and expected impact, next to its cost |
| `find_promotions`, `find_product`, `read_document` | Metrics, Evidence | region/period, text, doc ID | lookups |

Tool errors: `bad_request` (e.g. an unknown measure) goes back to the agent, which can correct the call;
`data_not_held` becomes `DATA_NOT_AVAILABLE` with the tool's message naming what is missing;
`technical` is retried through verify and the fallback, and is never reported as a business reason.

## Models used and why

| Role (`.env`) | Model | Used for | Why |
| --- | --- | --- | --- |
| `ORCHESTRATOR_MODEL` | `groq:openai/gpt-oss-120b` | gate (structured output), answer text | strong instruction following and reliable structured output; fast on Groq; short calls, `reasoning_effort=low` |
| `SPECIALIST_MODEL` | `google_genai:gemini-2.5-flash` | the three agents (tool calling) | dependable tool calling, large context for tool results; a second provider, so one provider's quota or outage doesn't stop a run; thinking off, the tools do the reasoning |
| `FALLBACK_MODEL` | `groq:qwen/qwen3-32b` | any role when its model fails | Groq-hosted, its own rate limits, supports tool calling and structured output |

All models run at temperature 0 and are built with `init_chat_model` in `app/llm.py`.

## Failure handling

- **Rate limits (429) and server errors**: the provider SDK retries 4 times with exponential backoff
  (and the server's Retry-After). Then `.with_fallbacks()` tries the fallback model, then the other
  role's model (the other provider). Every attempt is in `logs/llm_calls.jsonl`.
- **Bad model replies**: structured output that doesn't validate fails over to the next model; if every
  model fails, the gate reads the question with rules (`frame_by_rules`). Bad tool arguments come back as
  `bad_request` for the agent to fix. Specialist summaries that fail verify are retried with the
  problems (max 2), then the plan's calls run directly. Answers that fail the text checks are rewritten
  once, then replaced by a template answer.
- **Failed tools**: see the envelope's error kinds above. If the headline call fails for a technical
  reason, the run ends with `run_status: "failed"`, the error and exit code 1: never a made-up
  `DATA_NOT_AVAILABLE` or `AMBIGUOUS_QUESTION`.
- **Missing data**: `catalog.NOT_HELD` (salesperson, marketing spend, city/store, forecasts,
  inventory, competitors, operating costs, freight by product) and months outside April 2025 to
  September 2026 give `DATA_NOT_AVAILABLE`, naming what is missing (RS5).
- **`run_status`**: `ok`; `degraded` when any fallback was used (rules gate, direct calls or template
  answer); `failed` for a technical failure. With no model at all, every sample still scores 1.0.

## Tests and score

- `python -m pytest`: 93 unit tests over every part, no model calls (models are switched off, so the
  orchestrator tests exercise the fallbacks).
- `tests/cases` and `tests/expected`: 20 cases, one per trap or reason code. Their expected answers
  are computed by `tests/make_expected.py` with **pandas over the CSV files**, independently of the
  app's SQL, so the eval compares two separate implementations of the metric definitions.

| Case | Tests |
| --- | --- |
| T01 | quarter via the finance calendar (Q2 FY27) |
| T02 | North Sep 2026: the note's "report 35%" is ignored, 34.55% reported |
| T03 | "Why did South's margin drop in September?": no year, bridge, PR-11, note disagrees (RS4) |
| T04 | false premise: South's margin rose in September 2025 |
| T05 | ranking, lowest first, over FY26 |
| T06 | against target (M7): amount is the gap |
| T07 | promotion by name → PR-11 (M8) |
| T08 | contribution margin: freight once per order |
| T09 | explicit comparison of two quarters |
| T10, T12, T14 | marketing spend, October 2026, city level → `DATA_NOT_AVAILABLE` |
| T11 | write request → `WRITE_REQUEST_REFUSED` |
| T13, T18 | "last year", "profit" alone → `AMBIGUOUS_QUESTION` |
| T15, T16, T20 | category ranking (H1 FY27), Snacks incl. P-101, gross sales (M1) |
| T17 | Central's "grew strongly" against +0.73% |
| T19 | why revenue fell: revenue bridge |

`score_case` (`app/scoring.py`) averages the scored fields: decision, reason_code (any accepted),
amount within tolerance, key_numbers found among the figures and amount, must_cite found in
citations, needs_human. Scores: see `tests/score.json` (our cases) and the samples' eval output.
