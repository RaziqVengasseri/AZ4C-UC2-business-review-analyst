"""Where things live: the code, the data pack, the logs and the mock system.

DATA_DIR comes from the environment (default: the repository root), as COMMON.md asks.
It is read on every call, so a test or a shell can point the app at another copy of the pack.
"""
import os
from pathlib import Path

# No cloud service except the model APIs: LangChain's tracing to LangSmith stays off,
# even if the shell has it switched on.
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"

CODE_DIR = Path(__file__).resolve().parent.parent  # .../code
REPO_DIR = CODE_DIR.parent  # the repository root
MOCK_SYSTEM = REPO_DIR / "mock_system"  # the only place the app writes business output
LOG_DIR = CODE_DIR / "logs"  # model-call log and run traces


def data_dir() -> Path:
    """The data pack folder: DATA_DIR if set (and not empty), else the repository root."""
    return Path(os.environ.get("DATA_DIR") or REPO_DIR).resolve()


def db_path() -> Path:
    return data_dir() / "data" / "sales.sqlite"


def docs_dir() -> Path:
    return data_dir() / "docs"
