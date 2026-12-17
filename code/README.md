# Business review analyst

Answers one CFO question in plain English from the Saffron Trail Foods sales data, with numbers
that add up, the queries behind them, and citations; then, once the finance controller approves,
files the answer in `mock_system/report_store/`. Use case 2 of the AZ4C pack (Associate track:
Part A, plus the Part B approval step).

## Architecture

![The whole system: the chat page and the command line, the LangGraph pipeline, the models, the tools, the read-only data pack and the outputs](docs/architecture-overview.png)

![The path of one question: gate, plan, specialists, verify, write answer, approval and save, with the side paths](docs/question-flow.png)

The same pipeline in detail, with each agent's tools and every check (the SVG sources of all three
images are next to them in `docs/`):

![How one question is answered](docs/uc2-architecture.png)

## Set up and run

Python 3.12 is required (`uv python install 3.12` installs it next to other versions).

```powershell
cd code
uv venv .venv --python 3.12 --seed     # --seed puts pip in it; or: py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1             # macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
Copy-Item .env.example .env            # macOS/Linux: cp .env.example .env
# put your GROQ_API_KEY and GEMINI_API_KEY in .env
python -m app check-models             # one short prompt to each role's model
python -m app run --case ../samples/UC2-S01.json --out out/UC2-S01.json --auto-approve
python -m app eval --cases ../samples
python -m app eval --cases tests/cases # writes tests/score.json
python -m app ui                       # optional: the chat page with each run's backend log
python -m pytest                       # 155 unit tests, no model calls, about 1 minute
```

**Approval (Part B).** The finance controller approves every answer before it goes into the
leadership report. Without `--auto-approve`, `run` writes the result, prints the answer and waits:

```powershell
python -m app run --case ../samples/UC2-S02.json --out out/UC2-S02.json   # prints the run ID
python -m app approve <run_id> --action approve                               # files the report
python -m app approve <run_id> --action reject                                # writes nothing
python -m app approve <run_id> --action change --note "say it in one sentence"  # rewrites, asks again
```

The run pauses inside the graph (LangGraph `interrupt()` in the `approval` node); its state is kept
in `logs/checkpoints.sqlite` (a local file, `SqliteSaver`, restoring only our own state types), so
`approve` resumes it from a new process. `eval` always approves automatically. A question that ends
with `cannot_answer` has nothing to approve and is filed straight away. The run ID is the result's
`trace_id`.

**Chat page (optional).** `python -m app ui` opens `http://127.0.0.1:8765/` in the browser: ask a
question, read the answer with its citations, figures, SQL and filed report, and approve, reject or ask
for a change. Under each answer a **Backend log** (open or hide it) shows every step as it happens:
each graph node and how long it took; the gate's model call (its prompt and structured reply) and the
frame code made of it; the plan; every model call of each specialist and every tool call with its
arguments, the data it returned and its SQL; verify; the answer checks; the approval pause and resume;
the schema check and the filed report. Fallbacks show up too (a model's 429 and the next model taking
over). Runs asked on the page are kept in `logs/ui_runs/` and can be shown again under **Past runs**
without calling a model, at once or step by step at their original pace; `/?run=<trace_id>` opens one
directly (add `&play=1` to play it).

It is built on the standard library (`http.server`, no extra package), listens on 127.0.0.1 only,
refuses requests whose `Host` or `Origin` is another site, and the page loads nothing from the internet
(its Content-Security-Policy allows only its own files). It runs the same graph as `run` and `approve`.
The live detail comes from `tracing.listen()`: each node's start and end (`graph.watched`), each SQL
query (`db.py`), each model prompt and reply (`llm.py`) and each tool's data (`specialists.py`) go to
the page as they happen and stay out of the trace files. One run at a time.

![The chat page: a "why" question, its answer and the start of its Backend log](docs/ui-chat.png)

- The data pack is read from `DATA_DIR` (default: the repository root, which holds `data/`, `docs/`
  and `schema/`). PowerShell: `$env:DATA_DIR = "C:\path\to\pack"`; bash: `DATA_DIR=/path/to/pack python -m app ...`.
- Keys and provider addresses are read only from `GROQ_API_KEY`, `GROQ_BASE_URL`, `GEMINI_API_KEY`
  and `GEMINI_BASE_URL`. `ORCHESTRATOR_MODEL`, `SPECIALIST_MODEL` and `FALLBACK_MODEL` are optional.
- `run` prints the decision and exits with code 1 only if the run failed for a technical reason.
- The repository holds the pack exactly as downloaded (all 130 files match `pack.json`). On Windows
  with `core.autocrlf=true`, a clone turns the pack's text files into CRLF in the working copy, so
  their checksums differ there; `git -c core.autocrlf=false clone <url>` gives identical files. The
  app works either way.

What a run writes (nothing else is ever written; the database is opened read-only):

| Where | What |
| --- | --- |
| `--out` file | the result (`schema/result.schema.json` plus `run_status`) |
| `../mock_system/report_store/<case_id>.md` | the answer, figures, citations and queries, for the leadership report |
| `../mock_system/audit/query_log.jsonl` | every SQL query, with its parameters filled in, trace ID and timing |
| `logs/traces/<trace_id>.json` | the run step by step: gate, plan, every model call, tool call and check |
| `logs/llm_calls.jsonl` | one line per model call: node, model, time, tokens, ok or error |
| `logs/checkpoints.sqlite` | the state of runs waiting for approval |
| `logs/ui_runs/<trace_id>.jsonl` | chat page only: every step of the run as the page showed it |

**Outputs included in this repository.** Everything one `eval` run wrote, with the live models on 17
December 2026, for all 25 questions (`../samples` and `tests/cases`): the 25 results in `out/`, their
reports in `../mock_system/report_store/`, their traces in `logs/traces/`, every SQL query in
`../mock_system/audit/query_log.jsonl` and every model call in `logs/llm_calls.jsonl`. Other runs'
files stay out of git (`out/` and `logs/` are ignored; these were added on purpose).

## Design

**Models read and write language; code makes every number and every decision.** A LangGraph
`StateGraph` (`app/graph.py`) runs these nodes:

1. **gate**: the orchestrator model reads the question into a `QuestionFrame` (intent, measures,
   periods, region/channel/..., comparison, whether it asks to change data, data we don't hold, whether
   it's ambiguous). Code then decides, in a fixed order: nothing the data covers (a greeting, the weather,
   a joke, code: no measure, period, known name, target, promotion or note in its words or frame) →
   `AMBIGUOUS_QUESTION` with a message saying what can be asked (RS7; the result schema has no separate
   code for off-topic); change data → `WRITE_REQUEST_REFUSED` (RS6,
   naming the CFO's office and the planning system); data not held → `DATA_NOT_AVAILABLE` naming it (RS5);
   period or measure unclear → `AMBIGUOUS_QUESTION` (RS7); months outside the data → `DATA_NOT_AVAILABLE`.
   Code backs the model on everything that drives a decision. A plain reading of the question
   (`frame_by_rules`) fills any field the model left empty (periods, measures, region/channel/category,
   group-by, comparison); words for data we don't hold (salesperson, marketing spend, ...), "lowest", the
   direction a question claims ("why did it drop?") and "profit" with no qualifier are checked in code;
   the model's "ambiguous" flag is overruled when the calendar rules resolve the period (e.g.
   "September" with no year) and the question names a measure; an intent that needs a cue word
   (target, promotion, note, a write verb) stands only if the question has one; and text that is not
   a value (markup a model leaked into a field, the same word filed twice) is cleared. Every overrule
   is logged in the trace.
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
5. **write answer**: the specialist model writes 2 to 6 sentences; code fills `figures`, `amount`,
   `citations`, `queries`, `decision`, `reason_code`, `needs_human`. The text is checked (only our
   numbers, the headline number present, each metric ID cited by the tools and placed after the measure
   it defines, wrong premise / assumed year / RS4 / RS9 said, an explained change given with every
   driver of its bridge and said to add up (RS2), and a figure that only an ignored instruction asks for,
   like the North note's 35%, stated only as the note's request); up to two rewrites, then a template
   answer.
6. **approval**: answered questions wait for the finance controller (`python -m app approve`), unless
   `--auto-approve`; reject writes nothing, change sends the answer back to step 5 with the note.
7. **save**: the result is validated against `schema/result.schema.json`, then filed.

**How the orchestrator decides what runs next.** The routing functions are code over the state:
`after_gate` (early exit or plan), `next_specialist` (the first name in `pending`, else verify),
`after_verify` (write the answer, rerun the failing specialists, or fall back) and `after_approval`
(save, stop, or rewrite). No model decides the route.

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
| `get_metric` | Metrics | measure (M1–M6, discount rate, refunds, freight, units), period, region/channel/category/brand/product/customer, group_by | value, breakdown, rows with each group's share of the total, reconciled within ₹1 |
| `rank` | Metrics | measure, period, by, slice, top, lowest | ranked rows and the leader |
| `compare_periods` | Metrics, Variance | measure, period, previous / year_on_year / explicit base, optional group_by | both values, change, % change, direction; with group_by, every group ranked by its change |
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
| `ORCHESTRATOR_MODEL` | `groq:openai/gpt-oss-120b` | the gate (structured output): one call per question | strong instruction following and structured output; under a second per call on Groq; `reasoning_effort=low`. Groq's free tier allows it only 100 requests a day, so it makes one call per question and the answer text goes to the specialist model |
| `SPECIALIST_MODEL` | `google_genai:gemini-3.5-flash-lite` | the three agents (tool calling) and the answer text | picked by testing (December 2026): about 2 s per tool-calling step with the right tool and arguments, where `gemini-3.5-flash` and `gemini-3.6-flash` were as accurate but took 10 to 25 s a call. A second provider, so one provider's quota or outage doesn't stop a run. Thinking set to minimal: the tools do the reasoning |
| `FALLBACK_MODEL` | `groq:qwen/qwen3.8-27b` | any role when its model fails | the Qwen model Groq serves now (`qwen3-32b` was withdrawn); its own rate limits; tool calling and structured output work. Reasoning off and at most 900 output tokens, because the on-demand tier allows it 1,000 output tokens a minute |

All models are built with `init_chat_model` in `app/llm.py` and asked for temperature 0. Gemini 3
models use fixed sampling and ignore temperature, which is acceptable here because the numbers and
decisions are code. `python -m app check-models` pings each role's model.

## Failure handling

- **Rate limits (429) and server errors**: the provider SDK retries 4 times with exponential backoff
  (and the server's Retry-After). Then `.with_fallbacks()` tries the fallback model, then the other
  role's model (the other provider). Every attempt is in `logs/llm_calls.jsonl`. Daily limits happen
  too: on our free-tier key both Groq models (gpt-oss-120b and Qwen) stop after 100 requests a day.
  During testing the gate carried on with Qwen, then with Gemini, which is why the gate fills whatever
  a model leaves out from the question itself.
- **Bad model replies**: structured output that doesn't validate fails over to the next model; if every
  model fails, the gate reads the question with rules (`frame_by_rules`). Bad tool arguments come back as
  `bad_request` for the agent to fix. Specialist summaries that fail verify are retried with the
  problems (max 2), then the plan's calls run directly. Answers that fail the text checks are rewritten
  up to twice, then replaced by a template answer.
- **Failed tools**: see the envelope's error kinds above. If the headline call fails for a technical
  reason, the run ends with `run_status: "failed"`, the error and exit code 1: never a made-up
  `DATA_NOT_AVAILABLE` or `AMBIGUOUS_QUESTION`.
- **Missing data**: `catalog.NOT_HELD` (salesperson, marketing spend, city/store, forecasts,
  inventory, competitors, operating costs, freight by product) and months outside April 2025 to
  September 2026 give `DATA_NOT_AVAILABLE`, naming what is missing (RS5).
- **`run_status`**: `ok`; `degraded` when any fallback was used (rules gate, direct calls or template
  answer); `failed` for a technical failure. With no model at all, every sample still scores 1.0.

## Tests and score

- The verify → retry → fallback loop is tested end to end with a scripted specialist that invents a
  number: one bad summary is retried with the problem as feedback and fixed; one that never improves
  ends in the fallback with `run_status: degraded` and the right numbers. (In 76 live runs on
  16 December verify never had to send work back, so these tests are what prove the loop.)
- Approval is tested end to end (models off): a run waits and files nothing; approve files the report;
  reject writes nothing; change rewrites and asks again; a `cannot_answer` result needs no approval.
- `python -m pytest`: 155 unit tests over every part, no model calls (models are switched off, so the
  orchestrator tests exercise the fallbacks). `tests/test_ui.py` runs the chat page's server on a free
  port: a question streams every step and waits for approval; approve files the report, reject writes
  nothing; a refused change needs no approval; bad requests, a second run at once and requests from
  another site are refused; the page loads nothing from the internet.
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
| T15, T16 | category ranking by gross sales (M1, H1 FY27), Snacks incl. P-101 |
| T17 | Central's "grew strongly" against +0.73% |
| T19 | why revenue fell: revenue bridge |
| T20 | which region's margin fell the most: ranking by change |

We also ran 16 unscored questions live, phrased the way hidden cases might be (top product, refunds,
contribution margin, company against target, year on year, a prompt injection in the question, sales
rep, a delete request, discounts, units, discount rate, best month, a forecast, the North note, a share
question). 15 were right first time; the share question gave Modern Trade's revenue instead of its
share, which is now handled (`share_of_total`) and tested.

`score_case` (`app/scoring.py`) averages the scored fields: decision, reason_code (any accepted),
amount within tolerance, key_numbers found among the figures and amount, must_cite found in
citations, needs_human.

**Scores** (live models, 17 December 2026, the final code in this repository; this run's outputs are
in the repository, see "Outputs included in this repository" above):

| Set | Score | Notes |
| --- | --- | --- |
| `../samples` (5) | **100%** | all `run_status: ok` |
| `tests/cases` (20) | **100%** (`tests/score.json`) | all `run_status: ok` |
| no model at all (fallback path only) | samples 100%, `tests/cases` 100% | what a run gives when every provider is down |

In this run the gate ran on gpt-oss-120b (once on Qwen, after a reply that failed Groq's schema check),
and the agents and the writer on Gemini. Three Gemini rate limits were absorbed by the fallback chain
(Qwen, then gpt-oss-120b) without degrading any run. All 106 model calls are in `logs/llm_calls.jsonl`.

The first live measurement (16 December, commit `eb4447d`) also scored 100% on both sets; T07 was
`degraded` there because all three models were rate-limited at its gate, so the rules reader read it,
correctly. Since then: the chat page; three answer checks (each metric ID follows its own measure, an
ignored instruction's figure is never stated as a fact, a "why" answer gives every driver); the margin
bridge's shares shown to the writer as percentages, not rupees; a clear message for off-topic
questions; "which state" and "each store" read as data not held; traces record paths relative to the
repository. All 155 unit tests pass.
