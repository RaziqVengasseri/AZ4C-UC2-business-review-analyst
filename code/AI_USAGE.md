# How I used AI coding tools

## Tools and what each did

| When | Tool | What for | In the activity log? |
| --- | --- | --- | --- |
| Before building | ChatGPT | Discussing the architecture: LangGraph orchestrator, the three specialists, verify in code, model roles. | No (outside the editor) |
| Before building | Claude Code, an earlier chat opened outside this project folder | Designing the architecture further and checking data facts with read-only SQL (sample values, refund timing, freight fan-out, the planted traps). | No: it was not opened in this folder, so the pack's hooks did not record it |
| Building | Claude Code (desktop app), opened in this project folder | Building the system part by part: setup, git, data gateway and metrics, calendar and bridge, tools and model layer, orchestrator, verify, tests, docs. Each part was tested before it was committed. | Yes: recorded by the pack's hooks |

## How the work was split

- I set the architecture and the rules before any code: models only read and write language; numbers,
  checks and decisions are plain code; every number traceable to a query.
- The assistant wrote the code and tests part by part. After each part it wrote a short learning note
  for me (what, why, how, concepts, interview questions); those notes are kept out of the repository.
- Expected answers for my own test cases are computed with pandas over the CSV files
  (`tests/make_expected.py`), not by the app, so the app is checked against a second calculation.
- Commits carry only my name.

## What I checked or changed myself

<!-- Edit this list before submitting: keep only what you actually did, and add your own checks. -->
- Reviewed each part's code and learning note before moving to the next.
- Re-ran `python -m pytest`, the samples and `tests/cases` myself.
- Checked the sample answers by hand against the data (e.g. South's August 2026 margin 34.67%).
