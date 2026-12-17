# How I used AI coding tools

## Tools and what each did

| When | Tool | What for | In the activity log? |
| --- | --- | --- | --- |
| Before building | ChatGPT | Discussing the architecture: LangGraph orchestrator, the three specialists, verify in code, model roles. | No (outside the editor) |
| Before building | Claude Code, an earlier chat opened outside this project folder | Designing the architecture further and checking data facts with read-only SQL (sample values, refund timing, freight fan-out, the planted traps). | No: it was not opened in this folder, so the pack's hooks did not record it |
| Building | Claude Code (desktop app), opened in this project folder | Building the system part by part (setup, git, data gateway and metrics, calendar and bridges, tools and model layer, orchestrator, verify, tests, docs), then testing it against the live models and fixing what the live runs showed, and adding the Part B approval step. Each part was tested before it was committed. | Yes: recorded by the pack's hooks |
| After the build | Claude Code (desktop app), same folder | At my request, the optional chat page (`python -m app ui`) with a backend log under each answer, so I can show what happens between a question and its answer in my explanation videos. Tested with the models off (`tests/test_ui.py`) and in a browser with the live models. The live runs it showed led to answer-check fixes (a metric ID after the wrong measure, the North note's 35% stated as a fact, a "why" answer without its drivers, the bridge's shares shown to the writer as rupees), each with a test. After I tested off-topic questions, also at my request: a clear message saying what can be asked when a question is about nothing the data covers (its tests found that "which state" questions were answered by region with the models off, which is fixed too). | Yes: recorded by the pack's hooks |

## How the work was split

- I set the architecture and the rules before any code: models only read and write language;
  numbers, checks and decisions are plain code; every number traceable to a query.
- The assistant wrote the code and tests part by part. After each part it wrote a short learning note
  for me (what, why, how, concepts, interview questions); those notes are kept out of the repository.
- Expected answers for my own test cases are computed with pandas over the CSV files
  (`tests/make_expected.py`), not by the app, so the app is checked against a second calculation.
- Live testing changed the design in places, each recorded in the README: the specialist model was
  chosen by measuring candidates, the answer writer moved to the specialist model (Groq's free-tier
  daily limit), and the gate got code checks for details the models got wrong.
- Commits carry only my name.

## What I checked or changed myself

- I chose the architecture and the rules above before the build started.
- I created the GitHub repository and the model API keys, and approved the first push.
- I asked for a learning note after every part, so that I can explain each file in the live review.
- I asked for the chat page and its backend log, to explain each run step by step in my videos.
<!-- Add anything else you checked or changed yourself before submitting. -->
