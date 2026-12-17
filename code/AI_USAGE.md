# AI Usage Disclosure

## Tools used

| Tool | Purpose | Activity recorded |
|---|---|---|
| ChatGPT | Architecture discussions, design alternatives and technical trade-offs | No — outside the project |
| Claude Code (outside the project folder) | Architecture refinement, data exploration with read-only SQL, and finding the data's pitfalls (refund timing, planted instructions) | No — outside the project |
| Claude Code (inside the project folder) | Writing the code, tests and documentation, debugging, and live testing | Yes — project activity hooks |

## My role and architectural decisions

I used AI coding tools to build the system quickly, while I set the architecture,
the requirements and how it is validated.

My key architectural decisions:

- Using LangGraph for multi-agent orchestration.
- Separating metric calculation, variance analysis and evidence retrieval into
  specialist agents.
- Avoiding LLM-generated SQL queries in favour of predefined, tested tools.
- Using Python and SQL for every calculation and check, and LLMs only for
  understanding questions and writing answers.
- Supporting configurable models from two providers (Groq and Gemini), with fallbacks.
- Including guardrails, source citations and the finance controller's approval
  before anything is filed.

## Implementation and validation

Claude Code wrote most of the code, tests and documentation, in small steps that
I directed; each step was tested before it was committed.

The system is validated with 155 automated tests, expected answers computed
independently with pandas, and live runs with the models: 100% on the samples
and on my 20 test cases.

Live testing found issues that were then fixed, each with a test: a metric ID
placed after the wrong measure, a figure that an instruction inside a manager's
note asked for, a "why" answer without its drivers, percentages shown to the
writer as rupees, and off-topic or unsupported questions.

## What I checked or did myself

- Directed the development of the chat interface and its backend log, to
  demonstrate the agent workflow.
- Tested unsupported and off-topic questions.
- Set up the GitHub repository and the model API keys.
- Used the step-by-step explanations to understand the system and prepare for
  the technical review.

## Transparency

AI tools wrote most of the implementation. In-project AI coding activity is
recorded by the provided activity hooks. The initial architecture discussions
and data exploration happened outside the project folder.
