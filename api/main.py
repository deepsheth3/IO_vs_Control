"""
FastAPI backend: GET /api/eda (summary + series), POST /api/chat (agent with session history + cmd tools).
"""
import json
import os
import re
import uuid
from pathlib import Path

# Load .env from project root so GEMINI_API_KEY / GOOGLE_API_KEY are set
try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
except Exception:
    pass

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("DOTNEX_DATA_DIR", str(ROOT / "data"))).resolve()
MEMORY_DIR = Path(os.environ.get("MEMORY_DIR", str(ROOT / "memory"))).resolve()
FIG_DIR = Path(os.environ.get("DOTNEX_FIG_DIR", str(ROOT / "figures"))).resolve()
FIG_DIR_FALLBACK = (ROOT / "deliverables" / "figures").resolve()
IO_SUMMARY_PATH = DATA_DIR / "io_eda_summary.json"
CONTROL_SUMMARY_PATH = DATA_DIR / "control_eda_summary.json"
IO_SERIES_PATH = DATA_DIR / "io_eda_series.json"
CONTROL_SERIES_PATH = DATA_DIR / "control_eda_series.json"
SUMMARY_PATH = IO_SUMMARY_PATH  # for indexer/chat
INDICES_DIR = MEMORY_DIR / "indices"
SESSIONS_DIR = MEMORY_DIR / "sessions"

# EDA figure names: base_suffix (run_eda.py writes e.g. tweet_volume_io.png, tweet_volume_control.png)
FIGURE_BASES = ["tweet_volume", "top_hashtags_count", "top_hashtags_engagement", "top_hashtag_pairs", "top_domains", "top_power_users"]
EDA_FIGURE_NAMES = [f"{b}_io" for b in FIGURE_BASES] + [f"{b}_control" for b in FIGURE_BASES] + ["narrative_connections_graph"]


def _figure_path(name: str) -> Optional[Path]:
    """Return path to figure file if it exists (FIG_DIR or fallback)."""
    base = name if name.endswith(".png") else f"{name}.png"
    for d in (FIG_DIR, FIG_DIR_FALLBACK):
        p = d / base
        if p.is_file():
            return p
    return None


app = FastAPI(title="DotNex API", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True, allow_methods=["*"], allow_headers=["*"])


@app.get("/api/eda")
def get_eda():
    """Return EDA summary + series for both IO and control."""
    out = {}
    if IO_SUMMARY_PATH.is_file():
        with open(IO_SUMMARY_PATH, "r", encoding="utf-8") as f:
            out["summary"] = json.load(f)
    else:
        raise HTTPException(status_code=404, detail="Run EDA first: python run_eda.py")
    if IO_SERIES_PATH.is_file():
        with open(IO_SERIES_PATH, "r", encoding="utf-8") as f:
            out["series"] = json.load(f)
    if CONTROL_SUMMARY_PATH.is_file():
        with open(CONTROL_SUMMARY_PATH, "r", encoding="utf-8") as f:
            out["control_summary"] = json.load(f)
    if CONTROL_SERIES_PATH.is_file():
        with open(CONTROL_SERIES_PATH, "r", encoding="utf-8") as f:
            out["control_series"] = json.load(f)
    overview_path = IO_SUMMARY_PATH.parent / "eda_narrative_overview.json"
    if overview_path.is_file():
        with open(overview_path, "r", encoding="utf-8") as f:
            out["narrative_overview"] = json.load(f)
    return out


def _discover_figure_names() -> list[str]:
    """Return figure names that exist on disk (predefined list first, then any *_io.png / *_control.png in FIG_DIR)."""
    available = [n for n in EDA_FIGURE_NAMES if _figure_path(n) is not None]
    if available:
        return available
    for fig_dir in (FIG_DIR, FIG_DIR_FALLBACK):
        if not fig_dir.is_dir():
            continue
        for p in fig_dir.glob("*.png"):
            name = p.stem
            if name.endswith("_io") or name.endswith("_control"):
                available.append(name)
        if available:
            return sorted(set(available))
    return available


@app.get("/api/eda/figures/list")
def get_eda_figures_list():
    """Return list of available figure names (without .png) for the EDA page."""
    return {"figures": _discover_figure_names()}


@app.get("/api/eda/figures/{figure_name}")
def get_eda_figure(figure_name: str):
    """Serve a precomputed EDA figure by name (e.g. tweet_volume_io, top_hashtags_count)."""
    path = _figure_path(figure_name)
    if path is None:
        raise HTTPException(status_code=404, detail=f"Figure not found: {figure_name}. Run EDA first: python run_eda.py")
    return FileResponse(path, media_type="image/png")


def _session_path(session_id: str) -> Path:
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^\w\-]", "", session_id) or "default"
    return SESSIONS_DIR / f"{safe}.json"


def load_session(session_id: str) -> dict:
    path = _session_path(session_id)
    if not path.is_file():
        return {"messages": [], "current_file": None, "created_at": None, "updated_at": None}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_session(session_id: str, data: dict):
    path = _session_path(session_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


class ChatRequest(BaseModel):
    session_id: str = ""
    message: str


class ChatResponse(BaseModel):
    reply: str
    session_id: str = ""


def _ensure_indices():
    from api.memory_indexer import run_indexer
    # Run indexer if no tree yet (manifest or narrative/ missing)
    manifest_path = INDICES_DIR / "manifest.json"
    narrative_dir = INDICES_DIR / "narrative"
    need_index = (
        not INDICES_DIR.is_dir()
        or not manifest_path.is_file()
        or not narrative_dir.is_dir()
    )
    if need_index and IO_SUMMARY_PATH.is_file():
        run_indexer(str(IO_SUMMARY_PATH), str(INDICES_DIR))


def _build_tool_prompt() -> str:
    return """You are an expert assistant on the DotNex Twitter EDA dataset (influence operation vs control). You have full, granular access to all analysis results—no sampling; the data is complete. Memory is a TREE: folders contain files. Use paths like narrative/phrases_io.json.

FIRST STEP — Know the data: Run TOOL: cat manifest.json (or TOOL: ls then TOOL: ld narrative) to see the tree and paths. cat returns important parts only (top N entries + counts), not full file dumps. Use TOOL: grep <pattern> <path> to search within an index.

MEMORY TREE (paths use / e.g. narrative/phrases_io.json):
- manifest.json — Start here: describes folders and all paths.
- meta/ — io.json, control.json (tweet count, engagement Gini, script, etc.).
- hashtags/ — count_io.json, count_control.json, engagement_io.json, engagement_control.json.
- hashtag_pairs/ — io.json, control.json.
- domains/ — io.json, control.json.
- power_users/ — io.json, control.json.
- narrative/ — full.json (full bundle), overview.json (prose only), themes_more_io.json, themes_more_control.json, phrases_io.json, phrases_control.json, phrases_more_io.json, phrases_more_control.json, phrases_all.json, graph.json.

You have access to everything. Use TOOL: ls (top-level folders), TOOL: ld narrative (list narrative/*), TOOL: cat narrative/phrases_more_io.json (read file). Do not say you lack data—read the indices and answer.

Tools:
- TOOL: ls
- TOOL: ld <folder>   (e.g. ld narrative)
- TOOL: cat <path>    (e.g. cat narrative/phrases_io.json)
- TOOL: open file <path>
- TOOL: close file
- TOOL: grep <pattern> <path>
- TOOL: search <keyword>

Examples: TOOL: cat manifest.json   TOOL: cat narrative/phrases_more_io.json   TOOL: cat meta/io.json
When you have enough information, reply with your answer without a TOOL line."""


def _parse_tool_call(content: str) -> tuple:
    content = content.strip()
    for line in content.split("\n"):
        line = line.strip()
        if line.upper().startswith("TOOL:"):
            rest = line[5:].strip()
            parts = rest.split(maxsplit=1)
            first = (parts[0] or "").lower()
            arg = (parts[1] or "").strip().strip("'\"") if len(parts) > 1 else ""
            if first == "open" and (arg.lower() == "file" or arg.lower().startswith("file ")):
                name = "open file"
                arg = arg[5:].strip().strip("'\"") if arg.lower().startswith("file ") else ""
            elif first == "close" and (not arg or arg.lower() == "file"):
                name = "close file"
                arg = ""
            else:
                name = first
            args = {}
            if name in ("cat", "open file", "open", "ld") and arg:
                args["index_name"] = arg
            if name == "grep" and arg:
                args["pattern"] = arg
            if name == "search" and arg:
                args["keyword"] = arg
            return (name, args)
    return (None, None)


def _run_agent_turn(session_id: str, user_message: str) -> str:
    from api.agent_tools import run_tool

    _ensure_indices()
    session = load_session(session_id)
    messages = session.get("messages", [])
    session_state = {"current_file": session.get("current_file")}
    messages.append({"role": "user", "content": user_message})

    import google.generativeai as genai
    api_key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or "").strip()
    if not api_key:
        return "[Error: Set GEMINI_API_KEY or GOOGLE_API_KEY]"
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.0-flash")
    system = _build_tool_prompt()
    max_turns = 8
    final_reply = ""

    for _ in range(max_turns):
        context = system + "\n\n"
        for m in messages:
            context += f"{m['role'].upper()}: {m['content']}\n\n"
        context += "ASSISTANT:"
        try:
            r = model.generate_content(context)
            text = (r.text or "").strip()
        except Exception as e:
            text = f"[Error: {e}]"
        tool_name, tool_args = _parse_tool_call(text)
        if tool_name and tool_args is not None:
            result = run_tool(tool_name, tool_args, INDICES_DIR, session_state)
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user", "content": f"[Tool result]\n{result}"})
            continue
        final_reply = text
        break

    messages.append({"role": "assistant", "content": final_reply})
    session["messages"] = messages[-50:]
    session["current_file"] = session_state.get("current_file")
    save_session(session_id, session)
    return final_reply


@app.get("/api/chat/context")
def get_chat_context():
    """Return what context the chat agent has (IO only vs IO + Control)."""
    _ensure_indices()
    has_control = (INDICES_DIR / "meta_control.json").is_file()
    return {"has_control": has_control, "indices": "IO + Control" if has_control else "IO"}


@app.post("/api/chat", response_model=ChatResponse)
def post_chat(req: ChatRequest):
    session_id = req.session_id or str(uuid.uuid4())
    try:
        reply = _run_agent_turn(session_id, req.message)
    except Exception as e:
        reply = f"[Error: {type(e).__name__}: {e}]"
    return ChatResponse(reply=reply, session_id=session_id)


@app.on_event("startup")
def startup():
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    if SUMMARY_PATH.is_file():
        _ensure_indices()
