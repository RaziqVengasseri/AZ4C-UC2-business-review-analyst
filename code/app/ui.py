"""The chat page: ask a question in the browser and watch the run happen (python -m app ui).

A small web server from Python's standard library (http.server), so it adds no package and
nothing leaves the machine except the model calls the run makes anyway. It listens on 127.0.0.1
only, serves only requests that name it as their host, and the page loads no script, font or
style from the internet (its Content-Security-Policy says so). It runs the same graph as
`python -m app run` and `python -m app approve`:

    GET  /                  the chat page (app/static/chat.html, chat.css, chat.js)
    GET  /api/info          the model each role uses, and the sample questions
    POST /api/ask           {"question", "auto_approve"}: runs it. The reply is the run's steps as
                            they happen, one JSON object per line, ending with {"kind": "result"}
    POST /api/approve       {"run_id", "action", "note"}: resumes a paused run, replying the same way
    GET  /api/runs          runs asked from this page (logs/ui_runs/), newest first
    GET  /api/runs/<id>     one of them, step by step, to show it again without calling a model

The steps come from tracing.listen(): each node's start and end, each model call with its prompt
and reply, each tool call with its data and SQL, verification, the answer checks, approval and the
filed report. One run at a time: the app keeps the current run's trace in one place.
"""
import json
import os
import queue
import re
import socket
import sys
import threading
import webbrowser
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import config, graph, llm, tracing

STATIC = Path(__file__).with_name("static")
PAGES = {"/": ("chat.html", "text/html"), "/static/chat.css": ("chat.css", "text/css"),
         "/static/chat.js": ("chat.js", "text/javascript")}
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
DEFAULT_PORT = 8765
MAX_BODY = 20_000  # bytes
MAX_QUESTION = 1_000  # characters
MAX_NOTE = 500
RUN_ID = re.compile(r"[A-Za-z0-9_.-]{1,160}")
ACTIONS = ("approve", "reject", "change")

_busy = threading.Lock()  # one run at a time
_DONE = object()  # the end of a run's steps
_case_ids: set[str] = set()  # given out by this server


def runs_dir() -> Path:
    return config.LOG_DIR / "ui_runs"


# ---------------------------------------------------------------- the work behind the page

def ask(question: str, auto_approve: bool = False) -> dict:
    """Run one question as a case of its own, UI-<month><day>-<time>; its report is filed under that name."""
    stamp = f"UI-{datetime.now():%m%d-%H%M%S}"
    case_id, n = stamp, 1
    while case_id in _case_ids or (config.MOCK_SYSTEM / "report_store" / f"{case_id}.md").exists():
        n += 1
        case_id = f"{stamp}-{n}"
    _case_ids.add(case_id)
    return finish(graph.run({"case_id": case_id, "input": {"question": question}}, auto_approve=auto_approve))


def approve(run_id: str, action: str, note: str | None = None) -> dict:
    return finish(graph.approve(run_id, action, note))


def finish(result: dict) -> dict:
    """The result, with the report's text when this step filed one."""
    path = config.MOCK_SYSTEM / "report_store" / f"{result.get('case_id')}.md"
    filed = (result.get("run_status") != "failed" and result.get("approval") not in ("waiting", "rejected")
             and path.is_file())
    return {"result": result,
            "report": path.read_text(encoding="utf-8") if filed else None,
            "report_path": f"mock_system/report_store/{path.name}" if filed else None,
            "trace_path": f"code/logs/traces/{result.get('trace_id')}.json"}


def start(work) -> queue.Queue | None:
    """Run work() on a thread of its own and return the queue its steps arrive on, ending with
    _DONE. None when another run is still going."""
    if not _busy.acquire(blocking=False):
        return None
    steps: queue.Queue = queue.Queue()
    threading.Thread(target=_run, args=(work, steps), daemon=True).start()
    return steps


def _run(work, steps: queue.Queue) -> None:
    seen: list[dict] = []

    def viewer(step: dict) -> None:
        seen.append(step)
        steps.put(step)

    tracing.listen(viewer)
    try:
        try:
            last = {"kind": "result", **work()}
        except Exception as e:  # e.g. approving a run that is not waiting
            last = {"kind": "error", "message": f"{type(e).__name__}: {e}"}
        finally:
            tracing.unlisten(viewer)
        seen.append(last)
        steps.put(last)
        keep(seen)
    except Exception as e:  # never leave the page waiting
        print(f"chat page: could not keep the run's steps: {type(e).__name__}: {e}", file=sys.stderr)
    finally:
        steps.put(_DONE)
        _busy.release()


def keep(steps: list[dict]) -> None:
    """Add the steps to logs/ui_runs/<run id>.jsonl, so the page can show the run again.
    An approval adds its steps to the same file."""
    run_id = next((s["trace_id"] for s in steps if s.get("kind") in ("run_started", "run_resumed")), None)
    if not run_id:
        return
    path = runs_dir() / f"{run_id}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for s in steps:
            f.write(json.dumps(s, ensure_ascii=False, default=str) + "\n")


def read_steps(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def list_runs(limit: int = 40) -> list[dict]:
    """Runs asked from this page, newest first: the question and where each one ended."""
    folder = runs_dir()
    files = sorted(folder.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[:limit] \
        if folder.is_dir() else []
    out = []
    for path in files:
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        try:
            first, last = json.loads(lines[0]), json.loads(lines[-1])
        except (IndexError, ValueError):
            continue
        result = last.get("result") or {}
        out.append({"run_id": path.stem, "question": first.get("question", ""), "case_id": first.get("case_id"),
                    "when": datetime.fromtimestamp(path.stat().st_mtime).isoformat(timespec="seconds"),
                    "decision": result.get("decision"), "reason_code": result.get("reason_code"),
                    "approval": result.get("approval"), "run_status": result.get("run_status")})
    return out


def info() -> dict:
    """What the page shows before the first question: the models, and the sample questions."""
    samples = []
    for path in sorted((config.data_dir() / "samples").glob("*.json")):
        try:
            case = json.loads(path.read_text(encoding="utf-8"))
            samples.append({"case_id": case.get("case_id", path.stem), "question": case["input"]["question"]})
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return {"models": {"gate": llm.spec_for("orchestrator"), "specialists and writer": llm.spec_for("specialist"),
                       "fallback": llm.spec_for("fallback")},
            "data_found": config.db_path().is_file(), "samples": samples}


# ---------------------------------------------------------------- HTTP

class Handler(BaseHTTPRequestHandler):
    server_version = "UC2-chat"
    sys_version = ""

    def setup(self) -> None:
        super().setup()
        self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # send each step at once

    def log_message(self, format: str, *args) -> None:  # one short line per request
        sys.stderr.write(f"  {format % args}\n")

    def do_GET(self) -> None:
        if not self._local():
            return
        path = self.path.split("?", 1)[0]
        if path in PAGES:
            name, kind = PAGES[path]
            return self._send(HTTPStatus.OK, (STATIC / name).read_bytes(), f"{kind}; charset=utf-8")
        if path == "/api/info":
            return self._json(info())
        if path == "/api/runs":
            return self._json({"runs": list_runs()})
        if path.startswith("/api/runs/"):
            run_id = path.removeprefix("/api/runs/")
            file = runs_dir() / f"{run_id}.jsonl"
            if RUN_ID.fullmatch(run_id) and file.is_file():
                return self._json({"run_id": run_id, "steps": read_steps(file)})
        self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        raw = self._read()  # read first: answering before reading can reset the connection (Windows)
        if not self._local():
            return
        path = self.path.split("?", 1)[0]
        if path not in ("/api/ask", "/api/approve"):
            return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
        body = self._body(raw)
        if body is None:
            return
        if path == "/api/ask":
            question = str(body.get("question") or "").strip()
            if not question or len(question) > MAX_QUESTION:
                return self._json({"error": f"Ask a question of 1 to {MAX_QUESTION} characters."},
                                  HTTPStatus.BAD_REQUEST)
            auto = body.get("auto_approve") is True
            return self._stream(lambda: ask(question, auto))
        run_id, action = str(body.get("run_id") or ""), body.get("action")
        note = str(body.get("note") or "").strip() or None
        if not RUN_ID.fullmatch(run_id) or action not in ACTIONS or (note and len(note) > MAX_NOTE):
            return self._json({"error": f"Send a run_id, an action ({', '.join(ACTIONS)}) and, for a change, "
                                        f"a note of at most {MAX_NOTE} characters."}, HTTPStatus.BAD_REQUEST)
        self._stream(lambda: approve(run_id, action, note))

    # ------------------------------------------------------------ helpers

    def _local(self) -> bool:
        """Only a page served by this server may use it: the Host header (and the Origin, when the
        browser sends one) must name this server. Another website can't drive it through the
        browser (DNS rebinding) and spend the model quota."""
        port = self.server.server_address[1]
        ours = {f"127.0.0.1:{port}", f"localhost:{port}"}
        origin = self.headers.get("Origin")
        if self.headers.get("Host") in ours and (origin is None or origin.removeprefix("http://") in ours):
            return True
        self._json({"error": "forbidden"}, HTTPStatus.FORBIDDEN)
        return False

    def _read(self) -> bytes | None:
        """The request body, or None when it has no length or is too long (it is then not read)."""
        try:
            size = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return None
        return self.rfile.read(size) if 0 < size <= MAX_BODY else None

    def _body(self, raw: bytes | None) -> dict | None:
        if raw is None:
            self._json({"error": f"Send a JSON body of at most {MAX_BODY:,} bytes."}, HTTPStatus.BAD_REQUEST)
            return None
        try:
            body = json.loads(raw)
        except ValueError:
            body = None
        if not isinstance(body, dict):
            self._json({"error": "The body must be a JSON object."}, HTTPStatus.BAD_REQUEST)
            return None
        return body

    def _stream(self, work) -> None:
        steps = start(work)
        if steps is None:
            return self._json({"error": "Another question is still running: wait for it to finish."},
                              HTTPStatus.CONFLICT)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self._common_headers()
        self.end_headers()  # no Content-Length: the reply ends when the run does (HTTP/1.0)
        while (step := steps.get()) is not _DONE:
            try:
                self.wfile.write((json.dumps(step, ensure_ascii=False, default=str) + "\n").encode("utf-8"))
            except OSError:  # the page was closed: the run finishes anyway and is kept in logs/ui_runs
                return

    def _send(self, status: HTTPStatus, body: bytes, kind: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self._common_headers()
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data, status: HTTPStatus = HTTPStatus.OK) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False, default=str).encode("utf-8"),
                   "application/json; charset=utf-8")

    def _common_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Security-Policy", CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # on Windows it would let a second server share the port


def make_server(port: int = DEFAULT_PORT) -> Server:
    return Server(("127.0.0.1", port), Handler)


def serve(port: int = DEFAULT_PORT, open_browser: bool = True) -> None:
    try:
        server = make_server(port)
    except OSError as e:
        sys.exit(f"Can't use port {port} ({e.strerror or e}). Try: python -m app ui --port {port + 1}")
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Chat page: {url}\nIt runs on this computer only. Press Ctrl+C to stop it.", flush=True)
    if open_browser:
        threading.Timer(0.6, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        server.server_close()
