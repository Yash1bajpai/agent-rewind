"""The agent's tools.

Every path is resolved against one workspace directory (REWIND_ROOT, default
the current directory), and anything that escapes it is refused. Two tools can
change the machine - write_file and run_python - and both sit behind the
approval gate in graph.py.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

from langchain_core.tools import tool

#: Tools that change something and therefore need a human yes.
APPROVAL_REQUIRED = frozenset({"write_file", "run_python"})

MAX_READ_CHARS = 8000
MAX_SCAN_BYTES = 1_000_000


def workspace_root() -> Path:
    return Path(os.environ.get("REWIND_ROOT", ".")).resolve()


def _resolve(path: str) -> Path:
    root = workspace_root()
    target = (root / path).expanduser().resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"refused: {path!r} is outside the workspace ({root})")
    return target


def _relative(target: Path) -> str:
    return str(target.relative_to(workspace_root())) or "."


@tool
def list_files(path: str = ".") -> str:
    """List the files and folders under a path in the workspace."""
    target = _resolve(path)
    if not target.is_dir():
        return f"not a directory: {path}"
    rows = []
    for entry in sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name.lower())):
        kind = "dir " if entry.is_dir() else "file"
        rows.append(f"{kind} {_relative(entry)}")
        if len(rows) >= 200:
            rows.append("... (stopped at 200 entries)")
            break
    return "\n".join(rows) if rows else "(empty directory)"


@tool
def read_file(path: str, max_chars: int = MAX_READ_CHARS) -> str:
    """Read a text file from the workspace."""
    target = _resolve(path)
    if not target.is_file():
        return f"no such file: {path}"
    raw = target.read_bytes()[:MAX_SCAN_BYTES]
    if b"\x00" in raw:
        return f"{path} looks binary; not reading it"
    text = raw.decode("utf-8", errors="replace")
    if len(text) > max_chars:
        return text[:max_chars] + f"\n... (truncated, {len(text)} characters total)"
    return text


@tool
def search_text(pattern: str, path: str = ".", max_results: int = 20) -> str:
    """Search text files in the workspace for a regular expression."""
    root = _resolve(path)
    try:
        regex = re.compile(pattern)
    except re.error as exc:
        return f"bad pattern: {exc}"
    files = [root] if root.is_file() else sorted(root.rglob("*"))
    hits: list[str] = []
    for file in files:
        if not file.is_file() or file.stat().st_size > MAX_SCAN_BYTES:
            continue
        try:
            text = file.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for number, line in enumerate(text.splitlines(), 1):
            if regex.search(line):
                hits.append(f"{_relative(file)}:{number}: {line.strip()[:200]}")
                if len(hits) >= max_results:
                    return "\n".join(hits)
    return "\n".join(hits) if hits else "no matches"


@tool
def write_file(path: str, content: str) -> str:
    """Create or overwrite a file in the workspace. Needs approval."""
    target = _resolve(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return f"wrote {len(content)} characters to {_relative(target)}"


@tool
def run_python(code: str, timeout_s: int = 15) -> str:
    """Run a short Python snippet in the workspace and return its output. Needs approval."""
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code],
            cwd=workspace_root(),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return f"timed out after {timeout_s}s"
    parts = [f"exit {proc.returncode}"]
    if proc.stdout.strip():
        parts.append("stdout:\n" + proc.stdout.strip()[:4000])
    if proc.stderr.strip():
        parts.append("stderr:\n" + proc.stderr.strip()[:4000])
    return "\n".join(parts)


@tool
def fetch_url(url: str, max_chars: int = 4000) -> str:
    """Fetch a URL over http(s) and return its body as text."""
    if not url.lower().startswith(("http://", "https://")):
        return "refused: only http and https URLs"
    request = urllib.request.Request(url, headers={"User-Agent": "agent-rewind/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=10) as response:  # noqa: S310
            body = response.read(MAX_SCAN_BYTES)
    except Exception as exc:  # network errors are normal tool results
        return f"fetch failed: {type(exc).__name__}: {exc}"
    text = body.decode("utf-8", errors="replace")
    if len(text) > max_chars:
        return text[:max_chars] + f"\n... (truncated, {len(text)} characters total)"
    return text


TOOLS = [list_files, read_file, search_text, write_file, run_python, fetch_url]

TOOLS_BY_NAME = {t.name: t for t in TOOLS}
