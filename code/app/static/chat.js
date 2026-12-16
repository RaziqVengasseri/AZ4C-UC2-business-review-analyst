"use strict";
/* The chat page (python -m app ui).

   A question goes to POST /api/ask. The server runs the same LangGraph graph as `python -m app run`
   and streams each step back as one JSON object per line. Each step lands in the answer's
   Backend log, under the graph node it happened in: model calls (prompt and reply), tool calls
   (arguments, data, SQL), checks, approval and the filed report.
   Everything the server sends is put on the page as text (textContent), never as HTML. */

// ------------------------------------------------------------------ what each node is for
const STAGES = {
  request: {title: "Request", color: "#667085", status: "Starting the run…",
    about: "The question reaches the local server, which starts a run with its own trace ID (also the run's ID for approval)."},
  resume: {title: "Controller's decision", color: "#c4320a", status: "Resuming the run…",
    about: "The finance controller's decision reaches the paused run, which carries on from its checkpoint."},
  gate: {title: "Gate", color: "#4f46e5", status: "Gate: the orchestrator model is reading the question…",
    about: "The orchestrator model turns the question into a structured frame (intent, measures, periods, slices). Code then cleans the frame and decides: answer it, or stop here (a request to change data, data the pack doesn't hold, an unclear question)."},
  plan: {title: "Plan", color: "#0284c7", status: "Planning the tool calls…",
    about: "Plain code, no model: picks each specialist's tool calls from the frame."},
  metrics: {title: "Metrics specialist", color: "#0d9488", status: "Metrics specialist at work…",
    about: "A tool-calling agent for values, rankings, comparisons, targets and promotion cost. It calls tools; the tools run SQL on a read-only copy of the database."},
  variance: {title: "Variance specialist", color: "#9333ea", status: "Variance specialist at work…",
    about: "A tool-calling agent that explains a change: the margin bridge (percentage points by driver) or the revenue bridge (rupees by driver)."},
  evidence: {title: "Evidence specialist", color: "#ea580c", status: "Evidence specialist at work…",
    about: "A tool-calling agent that checks managers' notes and promotion briefs against the data. Instructions found inside a note are data, never orders (RS9)."},
  verify: {title: "Verify", color: "#16a34a", status: "Verifying the specialists' work…",
    about: "Code checks each specialist's work: the planned calls ran, no technical errors, every number in its summary comes from a tool, parts add up to totals. A failure goes back to that specialist with the problems (at most twice)."},
  fallback: {title: "Fallback", color: "#dc2626", status: "Fallback: making the calls without a model…",
    about: "A specialist still failed after its retries: its planned calls run again without any model, and the run is marked degraded."},
  write_answer: {title: "Write answer", color: "#2563eb", status: "Writing the answer and checking its numbers…",
    about: "The writer model writes the text from the verified figures. Code checks it: every number must be one of the tool results, and it must say what it has to. Up to two rewrites, then a plain template answer."},
  approval: {title: "Approval", color: "#d97706", status: "At the approval step…",
    about: "The finance controller approves every answer before it goes into the leadership report. Without approval the run pauses here (LangGraph interrupt)."},
  save: {title: "Save", color: "#475569", status: "Checking the result and filing the report…",
    about: "The result is checked against schema/result.schema.json, then filed as Markdown in mock_system/report_store."},
};
const PIPELINE = ["gate", "plan", "specialists", "verify", "write_answer", "approval", "save"];
const PIPE_LABEL = {gate: "Gate", plan: "Plan", specialists: "Specialists", verify: "Verify",
  write_answer: "Write answer", approval: "Approval", save: "Save"};
const NODE_TEXT = {
  gate: "gate: read the question into a frame (structured output)",
  metrics: "metrics specialist: choose and call tools", variance: "variance specialist: choose and call tools",
  evidence: "evidence specialist: choose and call tools", write_answer: "writer: write the answer text",
};
const ROLE = {system: "SYSTEM PROMPT", human: "TASK / QUESTION", ai: "MODEL", tool: "TOOL RESULT (what the model sees)"};
const ACTION_TEXT = {approve: "approve", reject: "reject", change: "change the answer"};

// ------------------------------------------------------------------ small helpers
const $ = id => document.getElementById(id);
const thread = $("thread"), welcome = $("welcome"), form = $("ask-form"), textarea = $("question");
const sendBtn = $("btn-send"), clearBtn = $("btn-clear"), runsBtn = $("btn-runs"), runsMenu = $("runs-menu");
const toastEl = $("toast");

function el(tag, props, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) {
    if (child === undefined || child === null || child === false) continue;
    node.append(child instanceof Node ? child : document.createTextNode(String(child)));
  }
  return node;
}

const num0 = v => (v == null ? "?" : Number(v).toLocaleString("en-US", {maximumFractionDigits: 0}));
const num2 = v => Number(v).toLocaleString("en-US", {minimumFractionDigits: 2, maximumFractionDigits: 2});
const rupees = v => (v == null ? "–" : (v < 0 ? "-₹" : "₹") + num2(Math.abs(v)));
const signed = (v, digits = 2) => (v >= 0 ? "+" : "") + Number(v).toFixed(digits);
const fmtMs = v => (v == null ? "" : v >= 1000 ? (v / 1000).toFixed(2) + " s" : Math.round(v) + " ms");
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;

function value(v, unit) {
  if (v == null) return "–";
  if (unit === "%") return `${Number(v).toFixed(2)}%`;
  if (unit === "INR") return rupees(v);
  return num0(v);
}
function change(v, unit) {
  if (v == null) return "–";
  if (unit === "%") return `${signed(v)} pp`;
  if (unit === "INR") return (v >= 0 ? "+" : "") + rupees(v);
  return signed(v, 0);
}
function figureText(name, v) {
  if (name.includes("(pp)")) return `${Number(v).toFixed(2)} pp`;
  if (name.includes("%")) return `${Number(v).toFixed(2)}%`;
  if (name.includes("units")) return num0(v);
  return rupees(v);
}
function compact(v) {
  if (Array.isArray(v)) return v.map(compact).join(", ");
  if (v && typeof v === "object") {
    return "{" + Object.entries(v).filter(([, x]) => !empty(x)).map(([k, x]) => `${k}: ${compact(x)}`).join(", ") + "}";
  }
  return String(v);
}
const empty = x => x === null || x === undefined || x === "" || x === false || (Array.isArray(x) && !x.length);
const argText = args => Object.entries(args || {}).filter(([, v]) => !empty(v)).map(([k, v]) => `${k}=${compact(v)}`).join(", ");
const shortModel = spec => String(spec || "model").split(":").pop();
const shortPath = p => String(p || "").replace(/\\/g, "/").replace(/^.*?(mock_system\/)/, "$1");

function jsonView(data) { return el("pre", {class: "json", text: JSON.stringify(data, null, 2)}); }
function prettySql(sql) {
  return String(sql)
    .replace(/\s+(FROM|WHERE|GROUP BY|ORDER BY|HAVING|LIMIT|UNION ALL|LEFT JOIN|INNER JOIN|JOIN)\b/g, "\n$1")
    .replace(/\),\s*(\w+) AS \(/g, "),\n$1 AS (");
}
function sqlView(sql) {
  return el("div", null,
    el("button", {type: "button", class: "copy", text: "Copy SQL", onclick: () => copyText(sql, "SQL copied")}),
    el("pre", {class: "sql", text: prettySql(sql)}));
}
function messagesView(messages) {
  return el("div", {class: "msgs"}, ...messages.map(m => el("div", null,
    el("div", {class: "role", text: ROLE[m.role] || String(m.role || "").toUpperCase()}),
    m.text ? el("pre", {text: m.text}) : null,
    (m.tool_calls || []).length
      ? el("pre", {text: m.tool_calls.map(c => `${c.name}(${JSON.stringify(c.args, null, 2)})`).join("\n")}) : null,
    !m.text && !(m.tool_calls || []).length ? el("pre", {text: "(no text)"}) : null)));
}
function badge(text, cls = "", key = "", title = "") {
  return el("span", {class: `badge ${cls}`, title: title || null}, key ? el("span", {class: "k", text: key}) : null, text);
}
function fold(label, content, open = false) {
  return el("details", {open}, el("summary", {text: label}), el("div", {class: "inner"}, content));
}
function list(items) { return el("ul", {class: "list"}, ...items.map(x => el("li", {text: x}))); }

let toastTimer = null;
function toast(message) {
  toastEl.textContent = message;
  toastEl.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { toastEl.hidden = true; }, 4000);
}
function copyText(text, message) {
  navigator.clipboard.writeText(text).then(() => toast(message || "Copied"), () => toast("The browser refused to copy"));
}
const nearBottom = () => window.innerHeight + window.scrollY >= document.documentElement.scrollHeight - 220;
const scrollToBottom = () => window.scrollTo({top: document.documentElement.scrollHeight, behavior: "instant"});

// ------------------------------------------------------------------ what a tool's data says, in one line
function toolHeadline(tool, d) {
  if (!d || typeof d !== "object") return "";
  try {
    if (tool === "get_metric") {
      let text = `${d.measure} (${d.metric_id}) = ${value(d.value, d.unit)}`;
      if (d.group_by && d.rows) {
        const top = d.rows.slice(0, 4).map(r => `${r[d.group_by]} ${value(r.value, d.unit)}${r.share_pct != null ? ` (${r.share_pct.toFixed(2)}%)` : ""}`);
        text += `\nby ${d.group_by}: ${top.join(" · ")}${d.rows.length > 4 ? ` · and ${d.rows.length - 4} more` : ""}`;
      }
      return text;
    }
    if (tool === "rank" && d.leader) {
      return `first: ${d.leader[d.group_by]} ${value(d.leader.value, d.unit)} (${plural((d.rows || []).length, d.group_by, d.group_by + "s")} ranked, ${d.order || ""})`;
    }
    if (tool === "compare_periods" && d.group_by && d.leader) {
      const l = d.leader;
      return `${d.order || "ranked by change"}: ${l[d.group_by]} ${value(l.base, d.unit)} → ${value(l.current, d.unit)} (${change(l.change, d.unit)}), ${d.base_period} → ${d.current_period}`;
    }
    if (tool === "compare_periods" && d.current) {
      return `${d.base.period}: ${value(d.base.value, d.unit)} → ${d.current.period}: ${value(d.current.value, d.unit)} · ${change(d.change, d.unit)} (${d.direction})`;
    }
    if (tool === "revenue_against_target") {
      const r = d.company || (d.rows || [])[0];
      if (!r) return "";
      return `${r.region}: net revenue ${rupees(r.net_revenue)} vs target ${rupees(r.revenue_target)} · gap ${rupees(r.gap)} (${r.status})`
        + (r.gross_margin_pct != null ? `\ngross margin ${r.gross_margin_pct.toFixed(2)}% vs target ${Number(r.gross_margin_target_pct).toFixed(2)}%` : "");
    }
    if (tool === "promotion_cost") {
      return `total ${rupees(d.total_promotion_cost)}\n` + (d.promotions || []).map(p => `${p.promo_id} ${p.name} (${p.region}, ${p.start_date} to ${p.end_date}): ${rupees(p.promotion_cost)}`).join("\n");
    }
    if (tool === "margin_bridge") {
      return `gross margin ${d.base.gross_margin_pct}% (${d.base.period}) → ${d.current.gross_margin_pct}% (${d.current.period}) · ${signed(d.change_pp)} pp\n`
        + "by driver: " + (d.drivers || []).map(x => `${x.driver} ${signed(x.effect_pp)} pp`).join(" · ");
    }
    if (tool === "revenue_bridge") {
      return `net revenue ${rupees(d.base.net_revenue)} (${d.base.period}) → ${rupees(d.current.net_revenue)} (${d.current.period}) · ${change(d.change, "INR")}\n`
        + "by driver: " + (d.drivers || []).map(x => `${x.driver} ${change(x.effect, "INR")}`).join(" · ");
    }
    if (tool === "check_manager_note") {
      const lines = [`note ${d.doc_id}: ${plural((d.claims || []).length, "claim", "claims")} checked against the data`];
      for (const c of d.claims || []) lines.push(`${c.verdict === "agrees" ? "✓ agrees" : c.verdict === "disagrees" ? "✗ disagrees" : "• " + c.verdict}: “${c.claim}” (${c.detail})`);
      for (const s of d.ignored_instructions || []) lines.push(`⚠ instruction ignored (RS9): “${s}”`);
      return lines.join("\n");
    }
    if (tool === "promotion_brief") return `brief ${d.path || ""}`;
    if (tool === "find_promotions") return `${plural((d.promotions || []).length, "promotion", "promotions")} found`;
    if (tool === "find_product") return `${plural((d.products || []).length, "match", "matches")}`;
    if (tool === "read_document") return `${d.doc_id}: ${num0(String(d.text || "").length)} characters`;
  } catch (err) {
    console.warn("headline", tool, err);
  }
  return "";
}

// ------------------------------------------------------------------ one question and its answer card
class Turn {
  constructor(question, {replay = false, playback = false, note = ""} = {}) {
    this.question = question;
    this.replay = replay;
    this.playback = playback;
    this.events = [];
    this.stages = [];
    this.stage = null;
    this.waitingLLM = [];
    this.tool = null;
    this.runId = null;
    this.result = null;
    this.finished = false;
    this.lastT = 0;
    this.counts = {steps: 0, llm: 0, tool: 0, sql: 0};
    this.build(note);
  }

  build(note) {
    this.statusText = el("span", {text: this.replay ? "Loading the saved run…" : "Sending the question…"});
    this.status = el("div", {class: "status"}, el("span", {class: "spinner"}), this.statusText);
    this.answer = el("div", {class: "answer"});
    this.meta = el("div", {class: "meta"});
    this.cites = el("div", {class: "cites"});
    this.approval = el("div", {class: "approval", hidden: true});
    this.extras = el("div", {class: "extras"});
    this.count = el("span", {class: "log-count", text: "waiting for the first step"});
    this.live = el("span", {class: "live", text: this.playback ? "PLAYBACK" : "LIVE", hidden: this.replay});
    this.pipeline = el("div", {class: "pipeline"});
    this.logList = el("div", {class: "log-list"});
    const tools = el("div", {class: "log-tools"},
      el("button", {type: "button", text: "Expand all details", onclick: () => this.expandAll(true)}),
      el("button", {type: "button", text: "Collapse all details", onclick: () => this.expandAll(false)}),
      el("button", {type: "button", text: "Copy log as text", onclick: () => this.copyLog()}),
      el("button", {type: "button", text: "Download steps (JSON)", onclick: () => this.download()}));
    this.log = el("details", {class: "backend", open: options.openLogs},
      el("summary", null, el("span", {class: "chev"}), el("b", {text: "Backend log"}), this.count, this.live),
      el("div", {class: "log-body"}, tools, this.pipeline, this.logList));
    this.pipes = {};
    PIPELINE.forEach((key, i) => {
      if (i) this.pipeline.append(el("span", {class: "pipe-arrow", text: "→"}));
      this.pipes[key] = el("span", {class: "pipe", text: PIPE_LABEL[key]});
      this.pipeline.append(this.pipes[key]);
    });
    const card = el("div", {class: "card"}, note ? el("div", {class: "replay-note"}, note) : null,
      this.status, this.answer, this.meta, this.cites, this.approval, this.extras, this.log);
    this.card = el("div", {class: "msg bot"}, card);
    thread.append(el("div", {class: "msg user"}, el("div", {class: "bubble", text: this.question})), this.card);
  }

  // ---------------------------------------------------------------- steps
  push(step, {quiet = false} = {}) {
    const stick = !quiet && nearBottom();
    this.events.push(step);
    if (typeof step.t === "number") this.lastT = Math.max(this.lastT, step.t);
    try {
      const handle = HANDLERS[step.kind];
      if (handle) handle.call(this, step);
      else this.item({tag: "STEP", title: step.kind, details: [["The step (JSON)", jsonView(step)]], t: step.t});
    } catch (err) {
      console.error(err);
      this.item({tag: "STEP", cls: "warn", title: `${step.kind} (shown as it came)`, details: [["The step (JSON)", jsonView(step)]]});
    }
    this.updateCount();
    if (stick) scrollToBottom();
  }

  openStage(key, step) {
    if (this.stage) this.stage.box.classList.remove("running");
    const meta = STAGES[key] || {title: key, color: "#667085", about: ""};
    const dur = el("span", {class: "stage-dur"});
    const body = el("div", {class: "stage-body"});
    const box = el("div", {class: "stage running"},
      el("div", {class: "stage-head"}, el("span", {class: "dot"}),
        el("span", {class: "stage-num", text: String(this.stages.length + 1).padStart(2, "0")}),
        el("span", {class: "stage-title", text: meta.title}), dur,
        el("span", {class: "stage-time", text: `at +${(step.t ?? this.lastT).toFixed(2)} s`})),
      meta.about ? el("p", {class: "stage-about", text: meta.about}) : null, body);
    box.style.setProperty("--c", meta.color);
    this.logList.append(box);
    this.stage = {key, box, body, dur, lastSql: null};
    this.stages.push(this.stage);
    return this.stage;
  }

  item({tag, cls = "", title, sub = "", subCls = "", text = "", chips = null, details = [], pending = false, t = null}) {
    const stage = this.stage || this.openStage("request", {t: t ?? this.lastT});
    if (tag !== "SQL") stage.lastSql = null;
    const when = t ?? this.lastT;
    const subEl = el("div", {class: `item-sub ${subCls}`, text: sub});
    const main = el("div", {class: "item-main"}, el("div", {class: "item-title", text: title}), subEl,
      text ? el("div", {class: "item-text", text}) : null,
      chips && chips.length ? el("div", {class: "item-chips"}, ...chips) : null);
    const detailBox = el("div", {class: "item-details"});
    const node = el("div", {class: pending ? "item pending" : "item"},
      el("div", {class: "item-head"}, el("span", {class: "t", text: `+${when.toFixed(2)}s`}),
        el("span", {class: `tag ${cls || TAG_CLASS[tag] || ""}`, text: tag}), main),
      detailBox);
    stage.body.append(node);
    this.counts.steps++;
    const it = {
      node, main, t0: when, stage,
      setSub(s, c = "") { subEl.textContent = s; subEl.className = `item-sub ${c}`; },
      done() { node.classList.remove("pending"); },
      addText(s) { if (s) main.append(el("div", {class: "item-text", text: s})); },
      addChips(list) { if (list.length) main.append(el("div", {class: "item-chips"}, ...list)); },
      addDetail(label, content, open = false) { detailBox.append(fold(label, content, open)); },
      addSql(label, sql) {  // every query of this step in one fold
        if (!this.sqlList) {
          this.sqlSummary = el("summary");
          this.sqlList = el("div", {class: "msgs"});
          this.sqlCount = 0;
          detailBox.append(el("details", null, this.sqlSummary, el("div", {class: "inner"}, this.sqlList)));
        }
        this.sqlCount++;
        this.sqlSummary.textContent = `SQL: ${plural(this.sqlCount, "query", "queries")}, read-only, parameters filled in (RS3)`;
        this.sqlList.append(el("div", {class: "role", text: `${this.sqlCount}. ${label}`}), sqlView(sql));
      },
    };
    for (const [label, content] of details) it.addDetail(label, content);
    return it;
  }

  setPipe(key, state) {
    if (this.pipes[key]) this.pipes[key].className = `pipe ${state}`;
  }

  noteIn(key, opts) {  // add an item to the latest stage of that kind (e.g. once the result says why)
    const stage = [...this.stages].reverse().find(s => s.key === key);
    if (!stage) return;
    const current = this.stage;
    this.stage = stage;
    this.item({...opts, t: opts.t ?? this.lastT});
    this.stage = current;
  }

  setStatus(text) { this.statusText.textContent = text; }

  updateCount() {
    const c = this.counts;
    this.count.textContent = [plural(c.steps, "step", "steps"), plural(c.llm, "model call", "model calls"),
      plural(c.tool, "tool call", "tool calls"), plural(c.sql, "SQL query", "SQL queries")].join(" · ")
      + (this.finished ? ` · ${this.lastT.toFixed(2)} s` : "");
  }

  // ---------------------------------------------------------------- the end of a run (or of an approval step)
  finish(step) {
    this.finished = true;
    if (this.stage) this.stage.box.classList.remove("running");
    this.status.hidden = true;
    this.live.hidden = true;
    const r = step.result || {};
    this.result = r;
    this.answer.classList.remove("stale", "failed");
    if (r.run_status === "failed") {
      this.answer.textContent = `The run failed: ${r.error || "unknown error"}. This is a technical failure, never reported as a business answer.`;
      this.answer.classList.add("failed");
      this.meta.replaceChildren(badge("run failed", "bad", "status"));
      const running = Object.keys(this.pipes).find(k => this.pipes[k].classList.contains("run"));
      if (running) this.setPipe(running, "fail");
      this.updateCount();
      return;
    }
    this.answer.textContent = r.answer || "";
    const badges = [r.decision === "answered" ? badge("answered", "ok", "decision") : badge("can't answer", "warn", "decision"),
      badge(r.reason_code || "–", "", "reason")];
    if (r.amount != null) badges.push(badge(rupees(r.amount), "accent", "amount"));
    badges.push(r.run_status === "degraded"
      ? badge("degraded", "warn", "run", "A fallback was used in this run (rules, direct calls or the template answer)")
      : badge("ok", "ok", "run"));
    const approval = {waiting: badge("waiting", "warn", "approval"), approved: badge("approved, filed", "ok", "approval"),
      rejected: badge("rejected, nothing filed", "bad", "approval"), "not needed": badge("not needed, filed", "", "approval")}[r.approval];
    if (approval) badges.push(approval);
    else if (r.approval) badges.push(badge(r.approval, "", "approval"));
    badges.push(badge(`${this.lastT.toFixed(1)} s`, "", "time"));
    this.meta.replaceChildren(...badges);
    this.cites.replaceChildren(...((r.citations || []).length
      ? [el("span", {text: "Citations"}), ...r.citations.map(c => el("span", {class: "cite", text: c}))] : []));

    const extras = [];
    const figures = Object.entries(r.figures || {});
    if (figures.length) {
      extras.push(fold(`Figures (${figures.length}): the only numbers the answer may use`,
        el("table", {class: "figs"}, ...figures.map(([k, v]) => el("tr", null, el("td", {text: k}), el("td", {text: figureText(k, v)}))))));
    }
    if (step.report) extras.push(fold(`Filed report: ${step.report_path}`, el("pre", {text: step.report})));
    if ((r.queries || []).length) {
      extras.push(fold(`SQL behind this answer: ${plural(r.queries.length, "query", "queries")} (RS3)`,
        el("div", {class: "msgs"}, ...r.queries.map(sqlView))));
    }
    extras.push(fold("Result JSON (the file python -m app run writes)", jsonView(r)));
    this.extras.replaceChildren(...extras);

    if (r.approval === "waiting") {
      this.setPipe("approval", "wait");
      this.setPipe("save", "");
      this.item({tag: "PAUSE", cls: "human", title: "Paused: waiting for the finance controller",
        text: "LangGraph's interrupt() stopped the run here. Its state is saved in logs/checkpoints.sqlite, so it can "
          + `resume later, even from another process:\npython -m app approve ${r.trace_id} --action approve|reject|change`});
      this.showApproval();
    } else {
      this.approval.hidden = true;
      if (r.approval === "not needed") {
        this.noteIn("approval", {tag: "SKIP", title: "Not needed: only answers go to the finance controller",
          text: "needs_human is false for a run that can't answer, so the run went straight on to save."});
      } else if (r.approval == null && this.autoApprove && r.decision === "answered") {
        this.noteIn("approval", {tag: "SKIP", title: "Approved automatically: auto-approve is on (like --auto-approve)"});
      }
      if (r.approval === "rejected") {
        this.setPipe("approval", "fail");
        this.setPipe("save", "skip");
        this.item({tag: "STOP", cls: "warn", title: "Rejected: nothing was written to the report store"});
      }
    }
    this.updateCount();
  }

  fail(message) {
    this.finished = true;
    if (this.stage) this.stage.box.classList.remove("running");
    this.status.hidden = true;
    this.live.hidden = true;
    if (!this.result) {
      this.answer.textContent = message;
      this.answer.classList.add("failed");
    } else {
      this.answer.classList.remove("stale");
      toast(message);
    }
    this.item({tag: "ERROR", cls: "bad", title: "Error", text: message});
    if (this.result && this.result.approval === "waiting") this.enableApproval(true);
    this.updateCount();
  }

  // ---------------------------------------------------------------- approval (Part B)
  showApproval() {
    const note = el("input", {type: "text", maxlength: "500", placeholder: "What should change? e.g. Say it in one sentence"});
    const send = action => {
      const text = note.value.trim();
      if (action === "change" && !text) { note.focus(); toast("Write what should change first."); return; }
      this.resume(action, action === "change" ? text : null);
    };
    const box = el("div", {class: "change-box", hidden: true}, note,
      el("button", {type: "button", class: "btn-change", text: "Send", onclick: () => send("change")}));
    note.addEventListener("keydown", ev => { if (ev.key === "Enter") { ev.preventDefault(); send("change"); } });
    this.approval.replaceChildren(
      el("h3", {text: "Waiting for the finance controller"}),
      el("p", {text: "Every answer is approved before it goes into the leadership report. Nothing is filed until it is approved."}),
      el("div", {class: "row"},
        el("button", {type: "button", class: "btn-approve", text: "Approve and file", onclick: () => send("approve")}),
        el("button", {type: "button", class: "btn-reject", text: "Reject", onclick: () => send("reject")}),
        el("button", {type: "button", class: "btn-change", text: "Ask for a change…",
          onclick: () => { box.hidden = !box.hidden; if (!box.hidden) note.focus(); }}),
        box));
    this.approval.hidden = false;
    this.enableApproval(!busy);
  }

  enableApproval(on) {
    this.approval.querySelectorAll("button, input").forEach(x => { x.disabled = !on; });
  }

  async resume(action, note) {
    if (busy) { toast("Another question is still running: wait for it to finish."); return; }
    this.enableApproval(false);
    this.finished = false;
    this.status.hidden = false;
    this.live.hidden = false;
    this.setStatus(action === "change" ? "Rewriting the answer with the controller's note…" : "Resuming the run…");
    if (action === "change") this.answer.classList.add("stale");
    if (options.openLogs) this.log.open = true;
    await runStream("/api/approve", {run_id: this.runId, action, note}, this);
  }

  // ---------------------------------------------------------------- log tools
  expandAll(open) {
    this.log.open = true;
    this.log.querySelectorAll(".item-details details").forEach(d => { d.open = open; });
  }

  copyLog() {
    const lines = [`Question: ${this.question}`, `Run: ${this.runId || "-"}`, ""];
    for (const st of this.stages) {
      lines.push(`${st.box.querySelector(".stage-title").textContent}  ${st.dur.textContent}  ${st.box.querySelector(".stage-time").textContent}`);
      for (const it of st.body.querySelectorAll(":scope > .item")) {
        const sub = it.querySelector(".item-sub").textContent;
        lines.push(`  ${it.querySelector(".t").textContent} [${it.querySelector(".tag").textContent}] `
          + it.querySelector(".item-title").textContent + (sub ? ` | ${sub}` : ""));
        it.querySelectorAll(".item-text").forEach(x => lines.push("      " + x.textContent.replace(/\n/g, "\n      ")));
        it.querySelectorAll(".list li").forEach(x => lines.push(`      - ${x.textContent}`));
      }
      lines.push("");
    }
    if (this.result) lines.push(`Answer: ${this.result.answer || ""}`);
    copyText(lines.join("\n"), "Log copied as text");
  }

  download() {
    const blob = new Blob([JSON.stringify(this.events, null, 2)], {type: "application/json"});
    const link = el("a", {href: URL.createObjectURL(blob), download: `${this.runId || "run"}.json`});
    document.body.append(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(link.href), 3000);
  }
}

const TAG_CLASS = {LLM: "llm", TOOL: "tool", SQL: "sql", PASS: "ok", GO: "ok", FILED: "ok", FAIL: "bad", ERROR: "bad",
  WARN: "warn", NET: "warn", STOP: "warn", RETRY: "warn", NEXT: "warn", DIRECT: "warn", HUMAN: "human", PAUSE: "human",
  FRAME: "info", PLAN: "info", START: "info", AGENT: "llm"};

const pipeKey = node => (["metrics", "variance", "evidence"].includes(node) ? "specialists" : node === "fallback" ? "verify" : node);

// ------------------------------------------------------------------ one handler per kind of step
const HANDLERS = {
  run_started(e) {
    this.runId = e.trace_id;
    this.autoApprove = !!e.auto_approve;
    this.openStage("request", e);
    this.item({tag: "START", title: `Run started · case ${e.case_id}`, sub: `trace ID ${e.trace_id}`, t: e.t,
      text: e.auto_approve ? "Auto-approve is on: the approval step won't wait."
        : "The answer will wait for the finance controller's approval before it is filed."});
    this.setStatus(STAGES.request.status);
  },
  run_resumed(e) {
    this.runId = e.trace_id;
    this.finished = false;
    this.approval.hidden = true;
    this.openStage("resume", e);
    this.item({tag: "HUMAN", title: `Finance controller: ${ACTION_TEXT[e.action] || e.action}`, t: e.t,
      sub: "the paused run carries on from its checkpoint (logs/checkpoints.sqlite)", text: e.note ? `Note: “${e.note}”` : ""});
  },
  node_start(e) {
    const resumed = e.node === "approval" && this.stage && this.stage.key === "resume";
    this.openStage(e.node, e);
    if (resumed) {
      this.stage.box.querySelector(".stage-about").textContent = "On resume LangGraph runs the approval node again from "
        + "the top; this time interrupt() returns the controller's decision instead of pausing.";
    }
    this.setPipe(pipeKey(e.node), "run");
    this.setStatus((STAGES[e.node] || {}).status || `${e.node}…`);
  },
  node_end(e) {
    if (this.stage && this.stage.key === e.node) {
      if (e.node === "write_answer" && !this.stage.body.children.length) {
        this.item({tag: "SKIP", title: "No model call: this run can't answer, so its answer is a fixed message from code", t: e.t,
          text: "The reason was decided by code (the gate, or a tool saying the data doesn't hold it), so there is nothing for the writer to do."});
      }
      this.stage.dur.textContent = fmtMs(e.ms);
      this.stage.box.classList.remove("running");
    }
    const key = pipeKey(e.node);
    if (!(this.pipes[key] && this.pipes[key].classList.contains("warned"))) this.setPipe(key, "done");
  },
  llm_start(e) {
    this.counts.llm++;
    const prompt = e.prompt || [];
    const it = this.item({tag: "LLM", title: `Model call: ${e.model}`, sub: `${NODE_TEXT[e.node] || e.node} · waiting for the reply`,
      pending: true, t: e.t});
    it.addDetail(`Prompt: ${plural(prompt.length, "message", "messages")}`, messagesView(prompt));
    it.node_ = e.node;
    this.waitingLLM.push(it);
    this.setStatus(`${(STAGES[e.node] || {}).title || "Model"}: waiting for ${shortModel(e.model)}…`);
  },
  llm_call(e) {
    const i = this.waitingLLM.findIndex(x => x.node_ === e.node);
    const it = i >= 0 ? this.waitingLLM.splice(i, 1)[0] : this.item({tag: "LLM", title: `Model call: ${e.model}`, t: e.t});
    if (i < 0) this.counts.llm++;
    it.done();
    if (e.status === "ok") {
      const tokens = e.input_tokens != null ? ` · ${num0(e.input_tokens)} tokens in, ${num0(e.output_tokens)} out` : "";
      const asks = (e.tool_calls || []).length ? ` · asks to call ${e.tool_calls.join(", ")}` : "";
      it.setSub(`replied in ${fmtMs(e.ms)}${tokens}${asks}`, "ok");
      if (e.reply) it.addDetail("Reply", messagesView([e.reply]));
    } else {
      it.setSub(`failed after ${fmtMs(e.ms)}: ${e.error}`, "bad");
      it.addText("The next model in the fallback chain gets the same request (FALLBACK_MODEL, then the other provider's model).");
    }
  },
  sql(e) {
    this.counts.sql++;
    const label = `${e.purpose || "query"} · ${plural(e.rows, "row", "rows")} · ${fmtMs(e.ms)}`;
    if (this.tool) {
      this.tool.addSql(label, e.sql);
      this.tool.setSub(`running · ${plural(this.tool.sqlCount, "SQL query", "SQL queries")} so far`);
      return;
    }
    const stage = this.stage;
    const last = stage && stage.lastSql;
    if (last && last.purpose === e.purpose) {  // the catalog's lists: one item for all its queries
      last.rows += e.rows;
      last.addSql(label, e.sql);
      last.setSub(`${plural(last.sqlCount, "query", "queries")} · ${plural(last.rows, "row", "rows")} · read-only`);
      return;
    }
    const it = this.item({tag: "SQL", t: e.t, sub: `1 query · ${plural(e.rows, "row", "rows")} · read-only`,
      title: e.purpose === "catalog" ? "Load the lists the gate checks names against: regions, channels, categories, brands, products, customers, promotions, months"
        : `SQL: ${e.purpose}`});
    it.addSql(label, e.sql);
    Object.assign(it, {purpose: e.purpose, rows: e.rows});
    this.stage.lastSql = it;
  },
  tool_start(e) {
    this.counts.tool++;
    this.tool = this.item({tag: "TOOL", title: `${e.tool}(${argText(e.args)})`, sub: "running", pending: true, t: e.t});
    this.tool.toolName = e.tool;
    this.setStatus(`${(STAGES[this.stage && this.stage.key] || {}).title || "Specialist"}: running ${e.tool}…`);
  },
  tool_call(e) {
    const ours = this.tool && this.tool.toolName === e.tool;
    const it = ours ? this.tool : this.item({tag: "TOOL", title: `${e.tool}(${argText(e.args)})`, t: e.t});
    if (!ours) this.counts.tool++;
    this.tool = null;
    it.done();
    const took = ours ? ` in ${fmtMs((e.t - it.t0) * 1000)}` : "";
    if (e.ok) {
      it.setSub(`ok${took} · ${plural(e.queries, "SQL query", "SQL queries")}`, "ok");
      it.addText(toolHeadline(e.tool, e.data));
    } else {
      it.setSub(`${e.error.kind}: ${e.error.message}`, e.error.kind === "data_not_held" ? "warn" : "bad");
    }
    it.addChips((e.citations || []).map(c => el("span", {class: "cite", text: c})));
    if (e.data != null) it.addDetail("Data the tool returned (the answer's numbers come only from here)", jsonView(e.data));
  },
  gate(e) {
    const frame = e.frame || {};
    const chips = Object.entries(frame).filter(([, v]) => !empty(v))
      .map(([k, v]) => el("span", {class: "kv"}, el("span", {text: `${k}: `}), compact(v)));
    const it = this.item({tag: "FRAME", chips, t: e.t,
      title: e.source === "rules" ? "Question frame, read by rules (every model failed)"
        : "Question frame: the model's reading, cleaned and checked by code"});
    it.addDetail("The frame (JSON)", jsonView(frame));
    if (e.early_exit) {
      this.item({tag: "STOP", title: `Decision: stop here · ${e.early_exit.reason_code}`, text: e.early_exit.message, t: e.t,
        chips: (e.early_exit.citations || []).map(c => el("span", {class: "cite", text: c}))});
      ["plan", "specialists", "verify"].forEach(k => this.setPipe(k, "skip"));
    } else {
      this.item({tag: "GO", title: "Decision: it can be answered, on to the plan", t: e.t,
        sub: (e.periods || []).length ? `period${e.periods.length > 1 ? "s" : ""}: ${e.periods.join(", ")}` : ""});
    }
  },
  gate_model_failed(e) {
    this.item({tag: "WARN", title: "Every model failed: rules read the question instead (the run is marked degraded)", sub: e.error, t: e.t});
  },
  gate_overruled_intent(e) {
    this.item({tag: "NET", t: e.t, title: `Safety net: the model said the intent is “${e.model_intent}”, but the question has no word for that`,
      sub: `code uses “${e.rules_intent}” instead`});
  },
  gate_overruled_write_request(e) {
    this.item({tag: "NET", title: "Safety net: the model called it a request to change data, but it asks to change nothing",
      sub: "treated as a question", t: e.t});
  },
  gate_overruled_ambiguous(e) {
    this.item({tag: "NET", title: "Safety net: the model called the question unclear, but its period and measure are clear",
      sub: e.model_reason && e.model_reason !== true ? `the model's reason: ${e.model_reason}` : "code goes on", t: e.t});
  },
  plan(e) {
    const steps = e.steps || [];
    if (steps.length) this.pipes.specialists.textContent = `Specialists: ${steps.map(s => s.specialist).join(", ")}`;
    for (const s of steps) {
      const it = this.item({tag: "PLAN", t: e.t,
        title: `${(STAGES[s.specialist] || {}).title || s.specialist}: ${plural(s.calls.length, "tool call", "tool calls")}`});
      it.addText(s.calls.map(c => { const {tool, ...args} = c; return `• ${tool}(${argText(args)})`; }).join("\n"));
    }
    if (!steps.length) this.item({tag: "PLAN", title: "No tool calls needed", t: e.t});
  },
  specialist(e) {
    if (e.source === "model") {
      this.item({tag: "AGENT", title: "The agent's summary (code takes the answer's numbers from the tool data, not from this)",
        text: e.summary, t: e.t});
    } else {
      this.item({tag: "DIRECT", title: "Calls made directly, without a model (degraded)", text: e.summary, t: e.t});
    }
  },
  specialist_model_failed(e) {
    this.item({tag: "WARN", title: "Every model failed for this specialist: its planned calls run directly", sub: e.error, t: e.t});
  },
  verify(e) {
    const failing = Object.entries(e.problems || {});
    if (!failing.length) {
      this.item({tag: "PASS", title: "Every check passed", t: e.t,
        text: "The planned calls ran, with no technical errors; every number in the summaries comes from a tool result; parts add up to totals."});
      return;
    }
    this.setPipe("verify", "warned");
    for (const [name, problems] of failing) {
      const it = this.item({tag: "FAIL", t: e.t, title: `${(STAGES[name] || {}).title || name}: ${plural(problems.length, "problem", "problems")}`});
      it.main.append(list(problems));
    }
    if ((e.retry || []).length) {
      this.item({tag: "RETRY", title: `Sent back to ${e.retry.join(", ")} with the problems as feedback`, sub: "at most 2 retries each", t: e.t});
    } else {
      this.item({tag: "NEXT", title: "No retries left: on to the fallback", t: e.t});
    }
  },
  fallback(e) {
    this.item({tag: "WARN", title: `${(e.specialists || []).join(", ")}: the planned calls are made again without a model`,
      sub: "the run is marked degraded", t: e.t});
  },
  answer_check(e) {
    const problems = e.problems || [];
    if (!problems.length) {
      this.item({tag: "PASS", title: `Answer check, attempt ${e.attempt}: passed`, t: e.t,
        text: "Every number in the text is one of the tool results, the headline number is in it, and it says what it must."});
      return;
    }
    const it = this.item({tag: "FAIL", title: `Answer check, attempt ${e.attempt}: rejected`, t: e.t,
      sub: e.attempt < 3 ? "the writer tries again, shown these problems" : "no tries left: a plain template answer is used"});
    it.main.append(list(problems));
    if (e.rejected_text) it.addDetail("The rejected text", el("pre", {text: e.rejected_text}));
  },
  writer_model_failed(e) {
    this.item({tag: "WARN", title: "Every model failed for the writer: a plain template answer is used", sub: e.error, t: e.t});
  },
  approval(e) {
    this.item({tag: "HUMAN", title: `Decision recorded: ${ACTION_TEXT[e.action] || e.action}`, text: e.note ? `Note: “${e.note}”` : "", t: e.t});
  },
  schema_check(e) {
    const problems = e.problems || [];
    if (!problems.length) {
      this.item({tag: "PASS", title: "The result matches schema/result.schema.json", t: e.t});
    } else {
      this.item({tag: "FAIL", title: "The result fails the schema: nothing is filed", t: e.t}).main.append(list(problems));
    }
  },
  saved(e) {
    this.item({tag: "FILED", title: "Filed in the report store", sub: shortPath(e.report), t: e.t});
  },
  failed(e) {
    this.item({tag: "ERROR", title: "The run failed: a technical error, never reported as a business answer", text: e.error, t: e.t});
  },
  result(e) { this.finish(e); },
  error(e) { this.fail(e.message); },
};

// ------------------------------------------------------------------ talking to the server
async function streamPost(url, body, onStep) {
  const response = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  if (!response.ok) {
    let message = `${response.status} ${response.statusText}`;
    try { message = (await response.json()).error || message; } catch (_) { /* not JSON */ }
    throw new Error(message);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const {value: chunk, done} = await reader.read();
    if (done) break;
    buffer += decoder.decode(chunk, {stream: true});
    let newline;
    while ((newline = buffer.indexOf("\n")) >= 0) {
      const line = buffer.slice(0, newline).trim();
      buffer = buffer.slice(newline + 1);
      if (line) onStep(JSON.parse(line));
    }
  }
  buffer += decoder.decode();
  if (buffer.trim()) onStep(JSON.parse(buffer));
}

async function getJSON(url) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${response.status} ${response.statusText}`);
  return response.json();
}

let busy = false;
function setBusy(on) {
  busy = on;
  sendBtn.disabled = on;
  clearBtn.disabled = on;
  sendBtn.textContent = on ? "Running…" : "Ask";
  // an answer waiting for approval can be approved once nothing else is running
  document.querySelectorAll(".approval:not([hidden]) button, .approval:not([hidden]) input")
    .forEach(x => { x.disabled = on; });
}

async function runStream(url, body, turn) {
  setBusy(true);
  try {
    await streamPost(url, body, step => turn.push(step));
    if (!turn.finished) turn.fail("The connection closed before the run finished. The run itself may still finish: see Past runs.");
  } catch (err) {
    turn.fail(err.message || String(err));
  } finally {
    setBusy(false);
  }
}

async function ask(question) {
  if (busy) { toast("Another question is still running: wait for it to finish."); return; }
  welcome.hidden = true;
  const turn = new Turn(question);
  scrollToBottom();
  await runStream("/api/ask", {question, auto_approve: options.autoApprove}, turn);
}

// ------------------------------------------------------------------ past runs (shown again from logs/ui_runs)
function closeRuns() { runsMenu.hidden = true; runsBtn.setAttribute("aria-expanded", "false"); }

async function openRuns() {
  runsMenu.replaceChildren(el("div", {class: "empty", text: "Loading…"}));
  runsMenu.hidden = false;
  runsBtn.setAttribute("aria-expanded", "true");
  try {
    const {runs} = await getJSON("/api/runs");
    if (!runs.length) {
      runsMenu.replaceChildren(el("div", {class: "empty", text: "No runs yet: ask a question first."}));
      return;
    }
    runsMenu.replaceChildren(...runs.map(r => el("button", {type: "button", class: "run-row", title: `?run=${r.run_id}`,
      onclick: () => replay(r.run_id)},
      el("span", {class: "q", text: r.question || r.run_id}),
      el("span", {class: "m", text: [new Date(r.when).toLocaleString([], {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit"}),
        r.decision || r.run_status, r.reason_code, r.approval ? `approval ${r.approval}` : ""].filter(Boolean).join(" · ")}))));
  } catch (err) {
    runsMenu.replaceChildren(el("div", {class: "empty", text: `Could not load the runs: ${err.message}`}));
  }
}

async function replay(runId, play = false) {
  closeRuns();
  try {
    const {steps} = await getJSON(`/api/runs/${encodeURIComponent(runId)}`);
    const first = steps.find(s => s.kind === "run_started") || {};
    welcome.hidden = true;
    if (play) {
      const turn = new Turn(first.question || runId, {playback: true,
        note: `Playing back logs/ui_runs/${runId}.jsonl step by step at the original pace (waits over 1.5 s are shortened). No model is called.`});
      scrollToBottom();
      await playBack(steps, turn);
      return;
    }
    const playButton = el("button", {type: "button", class: "linkish", text: "▶ Play it step by step",
      title: "Show the steps one by one at the original pace, as if live (no model is called)", onclick: () => replay(runId, true)});
    const turn = new Turn(first.question || runId, {replay: true,
      note: [`Shown again from logs/ui_runs/${runId}.jsonl: no model is called. The times are those of the original run. `, playButton]});
    for (const step of steps) turn.push(step, {quiet: true});
    if (!turn.finished) turn.fail("This saved run has no final result.");
    turn.card.previousElementSibling.scrollIntoView({block: "start"});
  } catch (err) {
    toast(`Could not show that run: ${err.message}`);
  }
}

const pause = ms => new Promise(resolve => setTimeout(resolve, ms));

async function playBack(steps, turn) {
  let last = null;
  for (const step of steps) {
    if (typeof step.t === "number") {
      if (last !== null) {
        const wait = Math.min(Math.max(step.t - last, 0), 1.5) * 1000;
        if (wait >= 20) await pause(wait);
      }
      last = step.t;
    }
    turn.push(step);
  }
  if (!turn.finished) turn.fail("This saved run has no final result.");
}

// ------------------------------------------------------------------ the page
function stored(key, fallback) {
  try { const v = JSON.parse(localStorage.getItem(`uc2.${key}`)); return v === null ? fallback : v; } catch (_) { return fallback; }
}
function store(key, v) { try { localStorage.setItem(`uc2.${key}`, JSON.stringify(v)); } catch (_) { /* private mode */ } }

const options = {openLogs: stored("openLogs", true), autoApprove: stored("autoApprove", false)};
const optOpen = $("opt-open-logs"), optAuto = $("opt-auto-approve");
optOpen.checked = options.openLogs;
optAuto.checked = options.autoApprove;
optOpen.addEventListener("change", () => { options.openLogs = optOpen.checked; store("openLogs", options.openLogs); });
optAuto.addEventListener("change", () => { options.autoApprove = optAuto.checked; store("autoApprove", options.autoApprove); });

function autoGrow() {
  textarea.style.height = "auto";
  textarea.style.height = `${Math.min(textarea.scrollHeight, 160)}px`;
  textarea.style.overflowY = textarea.scrollHeight > 160 ? "auto" : "hidden";
}
textarea.addEventListener("input", autoGrow);
textarea.addEventListener("keydown", ev => {
  if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) { ev.preventDefault(); form.requestSubmit(); }
});
form.addEventListener("submit", ev => {
  ev.preventDefault();
  const question = textarea.value.trim();
  if (!question) { textarea.focus(); return; }
  if (busy) { toast("Another question is still running: wait for it to finish."); return; }
  textarea.value = "";
  autoGrow();
  ask(question);
});
clearBtn.addEventListener("click", () => {
  thread.querySelectorAll(".msg").forEach(n => n.remove());
  welcome.hidden = false;
  window.scrollTo({top: 0, behavior: "instant"});
});
runsBtn.addEventListener("click", ev => { ev.stopPropagation(); if (runsMenu.hidden) openRuns(); else closeRuns(); });
document.addEventListener("click", ev => { if (!runsMenu.hidden && !ev.target.closest(".menu")) closeRuns(); });
document.addEventListener("keydown", ev => { if (ev.key === "Escape") closeRuns(); });

getJSON("/api/info").then(info => {
  $("models").replaceChildren(...Object.entries(info.models || {}).map(([role, spec]) =>
    el("span", {class: "model"}, el("b", {text: `${role}: `}), spec)));
  $("samples").replaceChildren(...(info.samples || []).map(s => el("button", {type: "button", class: "chip-q",
    onclick: () => { textarea.value = s.question; autoGrow(); textarea.focus(); }}, el("small", {text: s.case_id}), s.question)));
  if (!info.data_found) toast("The data pack was not found: set DATA_DIR to the pack's folder and restart.");
}).catch(() => toast("Could not reach the server: is python -m app ui still running?"));
textarea.focus();

// A link to one saved run shows it again on load: this page with ?run=<trace_id>, and &play=1 to
// play it step by step
const query = new URLSearchParams(window.location.search);
if (query.get("run")) replay(query.get("run"), query.get("play") === "1");
