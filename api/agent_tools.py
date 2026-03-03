"""
Cmd-style tools for the agent over memory/indices (tree: meta/, hashtags/, narrative/, ...).
ls = list top-level folders and root files; ld <folder> = list folder; cat <path> = read file.
"""
import json
import re
from pathlib import Path
from typing import Any, Optional

INDICES_ROOT = "indices"


def _normalize_path_arg(name: str) -> str:
    """Ensure path has .json if it looks like a file (has a slash, or no slash and not a known folder)."""
    name = name.strip().rstrip("/")
    if name.endswith(".json"):
        return name
    # If it contains a slash, last part is file
    if "/" in name:
        return name + ".json" if not name.split("/")[-1].endswith(".json") else name
    return name + ".json"


def _resolve_path(indices_dir: Path, name: str) -> Optional[Path]:
    """Resolve name to a path under indices_dir. Returns Path to file or dir, or None."""
    if not name:
        return None
    normalized = _normalize_path_arg(name)
    path = (indices_dir / normalized).resolve()
    try:
        if not path.is_relative_to(indices_dir.resolve()):
            return None
    except (ValueError, AttributeError):
        if ".." in path.parts:
            return None
    if path.is_file():
        return path
    if path.is_dir():
        return path
    # Try without .json for dir listing (e.g. ld narrative)
    if not normalized.endswith(".json"):
        return None
    p2 = indices_dir / name.rstrip(".json")
    if p2.is_dir():
        return p2
    return None


def _load_index(indices_dir: Path, name: str) -> Any:
    """Load JSON from tree path (e.g. narrative/phrases_io.json or meta/io.json). Returns None if not found."""
    path = _resolve_path(indices_dir, name)
    if path is None or not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _index_to_text(data: Any, max_entries: int = 100, max_chars: int = 5000) -> str:
    """Serialize index to text. max_chars=0 means no truncation (full content for agent)."""
    if isinstance(data, dict):
        out = json.dumps(data, ensure_ascii=False, indent=0)
        return out if not max_chars else out[:max_chars]
    if isinstance(data, list):
        entries = data if not max_chars else data[:max_entries]
        out = json.dumps(entries, ensure_ascii=False, indent=0)
        return out if not max_chars else out[: max_chars or 999999]
    return str(data)


def cmd_ls(indices_dir: Path) -> str:
    """List top-level: folders (meta/, hashtags/, ...) and root JSON files (manifest.json)."""
    if not indices_dir.is_dir():
        return "No indices directory."
    dirs = sorted(f.name + "/" for f in indices_dir.iterdir() if f.is_dir())
    files = sorted(f.name for f in indices_dir.iterdir() if f.is_file() and f.suffix == ".json")
    lines = dirs + files
    return "\n".join(lines) if lines else "Empty."


def cmd_ld(indices_dir: Path, index_name: Optional[str] = None) -> str:
    """List folder contents (e.g. ld narrative) or show summary of a file."""
    if not index_name:
        return cmd_ls(indices_dir)
    path = _resolve_path(indices_dir, index_name)
    if path is None:
        return f"Unknown path: {index_name}"
    if path.is_dir():
        names = sorted(f.name for f in path.iterdir() if f.suffix == ".json" or f.is_dir())
        return "\n".join(names) if names else "Empty folder."
    data = _load_index(indices_dir, index_name)
    if data is None:
        return f"Unknown path: {index_name}"
    if isinstance(data, dict):
        return "\n".join(data.keys())
    if isinstance(data, list):
        return f"{len(data)} entries. First keys: " + ", ".join(
            str(k) for k in (list(data[0].keys())[:10] if data and isinstance(data[0], dict) else [])
        )
    return str(data)[:500]


def _data_dir_from_indices(indices_dir: Path) -> Path:
    return indices_dir.resolve().parent.parent / "data"


def _load_fallback_from_data(indices_dir: Path, path_key: str, data_dir: Path) -> Any:
    """Load data from data/ for tree paths when not yet in indices (e.g. before indexer run)."""
    path_key = path_key.strip("/").replace("\\", "/")
    if path_key == "manifest.json":
        return {
            "description": "DotNex EDA memory (tree). Use cat <path> e.g. cat narrative/phrases_io.json",
            "tree": {"meta/": "io.json, control.json", "hashtags/": "count_io.json, count_control.json, ...", "narrative/": "full.json, overview.json, phrases_io.json, ..."},
            "paths": ["meta/io.json", "meta/control.json", "narrative/full.json", "narrative/phrases_io.json", "narrative/phrases_more_io.json", "..."],
            "usage": "TOOL: ls then TOOL: ld <folder> then TOOL: cat <path>",
        }
    if path_key == "narrative/full.json":
        p = data_dir / "eda_narrative_overview.json"
        if p.is_file():
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
    if path_key == "narrative/overview.json":
        p = data_dir / "eda_narrative_overview.json"
        if p.is_file():
            with open(p, "r", encoding="utf-8") as f:
                ov = json.load(f)
            return {k: ov[k] for k in ("io", "control", "connections") if k in ov and ov[k]}
    if path_key == "narrative/graph.json":
        p = data_dir / "eda_narrative_graph.json"
        if p.is_file():
            with open(p, "r", encoding="utf-8") as f:
                return json.load(f)
    if path_key in ("narrative/phrases_io.json", "narrative/phrases_control.json", "narrative/phrases_more_io.json", "narrative/phrases_more_control.json", "narrative/phrases_all.json"):
        p = data_dir / "eda_narrative_phrases.json"
        if p.is_file():
            with open(p, "r", encoding="utf-8") as f:
                ph = json.load(f)
            if path_key == "narrative/phrases_io.json":
                return ph.get("top_phrases_io", [])
            if path_key == "narrative/phrases_control.json":
                return ph.get("top_phrases_control", [])
            if path_key == "narrative/phrases_more_io.json":
                return ph.get("phrases_more_pushed_by_io", [])
            if path_key == "narrative/phrases_more_control.json":
                return ph.get("phrases_more_pushed_by_control", [])
            return ph
    if path_key in ("narrative/themes_more_io.json", "narrative/themes_more_control.json"):
        p = data_dir / "eda_narrative_themes.json"
        if p.is_file():
            with open(p, "r", encoding="utf-8") as f:
                th = json.load(f)
            return th.get("themes_more_pushed_by_io" if "io" in path_key else "themes_more_pushed_by_control", [])
        p = data_dir / "eda_narrative_overview.json"
        if p.is_file():
            with open(p, "r", encoding="utf-8") as f:
                ov = json.load(f)
            key = "narratives_more_pushed_by_io" if "io" in path_key else "narratives_more_pushed_by_control"
            return ov.get(key, [])
    return None


# Return only important parts (top N), not full files, to stay within context limits.
TOP_PHRASES_SHOWN = 80
TOP_THEMES_SHOWN = 50
TOP_HASHTAGS_DOMAINS_SHOWN = 50
TOP_POWER_USERS_SHOWN = 25
MAX_SUMMARY_CHARS = 50_000  # hard cap for any single cat


def _important_parts(data: Any, path_key: str) -> str:
    """Return only the important part of the data for context (top N + counts), not full dumps."""
    path_key = path_key.replace("\\", "/")
    # Small prose/overview: return as-is
    if path_key in ("manifest.json", "narrative/full.json", "narrative/overview.json", "narrative/graph.json"):
        out = _index_to_text(data, max_entries=99999, max_chars=0)
        return out[:MAX_SUMMARY_CHARS] + ("\n\n[Truncated.]" if len(out) > MAX_SUMMARY_CHARS else "")

    # Large phrase lists: top N + total count
    if "phrases" in path_key and isinstance(data, list):
        n = len(data)
        head = data[:TOP_PHRASES_SHOWN]
        out = json.dumps(head, ensure_ascii=False, indent=0)
        out += f"\n\n— Top {len(head)} of {n} total. Use grep <pattern> {path_key} to search."
        return out[:MAX_SUMMARY_CHARS]

    # Theme lists: top N + total count
    if "themes" in path_key and isinstance(data, list):
        n = len(data)
        head = data[:TOP_THEMES_SHOWN]
        out = json.dumps(head, ensure_ascii=False, indent=0)
        out += f"\n\n— Top {len(head)} of {n} total. Use grep <pattern> {path_key} to search."
        return out[:MAX_SUMMARY_CHARS]

    # phrases_all.json is a dict (top_phrases_io, etc.): summarize each key
    if path_key == "narrative/phrases_all.json" and isinstance(data, dict):
        lines = []
        for k, v in data.items():
            if isinstance(v, list):
                head = v[:TOP_PHRASES_SHOWN]
                lines.append(f"{k}: {len(v)} total. Top {len(head)}: " + json.dumps(head, ensure_ascii=False)[:2000])
            else:
                lines.append(f"{k}: {v}")
        out = "\n".join(lines)[:MAX_SUMMARY_CHARS]
        out += "\n\nUse grep <pattern> narrative/phrases_io.json (or phrases_more_io.json etc.) to search."
        return out

    # meta: usually small, return full
    if "meta/" in path_key and isinstance(data, dict):
        return _index_to_text(data, max_entries=999, max_chars=MAX_SUMMARY_CHARS)

    # hashtags (list of {hashtag, count} or similar): top N
    if "hashtags/" in path_key and isinstance(data, list):
        n = len(data)
        head = data[:TOP_HASHTAGS_DOMAINS_SHOWN]
        out = json.dumps(head, ensure_ascii=False, indent=0)
        out += f"\n\n— Top {len(head)} of {n} total."
        return out[:MAX_SUMMARY_CHARS]

    # domains, power_users: top N
    if ("domains/" in path_key or "power_users/" in path_key) and isinstance(data, list):
        cap = TOP_POWER_USERS_SHOWN if "power_users" in path_key else TOP_HASHTAGS_DOMAINS_SHOWN
        n = len(data)
        head = data[:cap]
        out = json.dumps(head, ensure_ascii=False, indent=0)
        out += f"\n\n— Top {len(head)} of {n} total."
        return out[:MAX_SUMMARY_CHARS]

    # hashtag_pairs: top N
    if "hashtag_pairs" in path_key and isinstance(data, list):
        n = len(data)
        head = data[:TOP_HASHTAGS_DOMAINS_SHOWN]
        out = json.dumps(head, ensure_ascii=False, indent=0)
        out += f"\n\n— Top {len(head)} of {n} total."
        return out[:MAX_SUMMARY_CHARS]

    # Default: cap size
    out = _index_to_text(data, max_entries=100, max_chars=MAX_SUMMARY_CHARS)
    return out[:MAX_SUMMARY_CHARS]


def cmd_cat(indices_dir: Path, index_name: str, max_entries: int = 80) -> str:
    path_key = _normalize_path_arg(index_name).replace("\\", "/")
    data = _load_index(indices_dir, index_name)
    if data is None:
        data = _load_fallback_from_data(indices_dir, path_key, _data_dir_from_indices(indices_dir))
    if data is None:
        return f"Unknown path: {index_name} (use ls then ld <folder> to see paths)"
    return _important_parts(data, path_key)


def cmd_grep(indices_dir: Path, pattern: str, index_name: Optional[str] = None) -> str:
    if not index_name:
        return "Use grep <pattern> <path> e.g. grep foo narrative/phrases_io.json"
    data = _load_index(indices_dir, index_name)
    if data is None:
        data = _load_fallback_from_data(indices_dir, _normalize_path_arg(index_name), _data_dir_from_indices(indices_dir))
    if data is None:
        return f"Unknown path: {index_name}"
    text = _index_to_text(data, max_entries=200)
    try:
        rx = re.compile(pattern, re.IGNORECASE)
    except re.error:
        rx = re.compile(re.escape(pattern), re.IGNORECASE)
    out = [line.strip() for line in text.split("\n") if rx.search(line)]
    return "\n".join(out[:50]) if out else "No matches."


def cmd_search(indices_dir: Path, keyword: str) -> str:
    if not indices_dir.is_dir():
        return "No indices directory."
    keyword_lower = keyword.lower()
    results = []
    for path in sorted(indices_dir.rglob("*.json")):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue
        text = _index_to_text(data, max_entries=150)
        if keyword_lower in text.lower():
            rel = path.relative_to(indices_dir)
            for line in text.split("\n"):
                if keyword_lower in line.lower():
                    results.append(f"[{rel}] {line.strip()[:120]}")
                    if len(results) >= 15:
                        break
        if len(results) >= 15:
            break
    return "\n".join(results) if results else "No matches."


def run_tool(name: str, args: dict, indices_dir: Path, session_state: dict) -> str:
    name = name.strip().lower()
    if name == "ls":
        return cmd_ls(indices_dir)
    if name == "ld":
        return cmd_ld(indices_dir, args.get("index_name") or session_state.get("current_file"))
    if name == "cat":
        idx = args.get("index_name") or session_state.get("current_file")
        if not idx:
            return "No path specified. Use cat <path> e.g. cat narrative/phrases_io.json"
        return cmd_cat(indices_dir, idx)
    if name in ("open file", "open"):
        idx = args.get("index_name") or args.get("file")
        if not idx:
            return "Usage: open file <path> e.g. open file narrative/phrases_io.json"
        path_key = _normalize_path_arg(idx).replace("\\", "/")
        if _load_index(indices_dir, idx) is not None or _load_fallback_from_data(indices_dir, path_key, _data_dir_from_indices(indices_dir)) is not None:
            session_state["current_file"] = path_key
            return f"Opened {session_state['current_file']}"
        r = _resolve_path(indices_dir, idx)
        if r is not None and r.is_dir():
            session_state["current_file"] = path_key.rstrip(".json") if path_key.endswith(".json") else path_key
            return f"Opened folder {session_state['current_file']}"
        return f"Unknown path: {idx}"
    if name in ("close file", "close"):
        session_state["current_file"] = None
        return "Closed file."
    if name == "grep":
        pattern = args.get("pattern") or args.get("query") or ""
        if not pattern:
            return "Usage: grep <pattern> <path>"
        idx = args.get("index_name") or session_state.get("current_file")
        return cmd_grep(indices_dir, pattern, idx)
    if name == "search":
        keyword = args.get("keyword") or args.get("query") or ""
        if not keyword:
            return "Usage: search <keyword>"
        return cmd_search(indices_dir, keyword)
    return f"Unknown tool: {name}. Available: ls, ld, cat, open file, close file, grep, search."
