"""
Build memory/indices/ as a tree: meta/, hashtags/, domains/, power_users/, narrative/, etc.
Run after EDA summary is updated. Safe to run multiple times (overwrites).
"""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("DOTNEX_DATA_DIR", str(ROOT / "data")))
MEMORY_DIR = Path(os.environ.get("MEMORY_DIR", str(ROOT / "memory")))
IO_SUMMARY_PATH = DATA_DIR / "io_eda_summary.json"
CONTROL_SUMMARY_PATH = DATA_DIR / "control_eda_summary.json"
INDICES_DIR = MEMORY_DIR / "indices"


def _ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def _write_json(dir_path: Path, filename: str, data) -> None:
    _ensure_dir(dir_path)
    path = dir_path / (filename if filename.endswith(".json") else f"{filename}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def run_indexer(summary_path=None, indices_dir=None):
    indices_dir = Path(indices_dir or INDICES_DIR)
    indices_dir.mkdir(parents=True, exist_ok=True)

    io_path = Path(summary_path or IO_SUMMARY_PATH)
    if not io_path.is_file():
        raise FileNotFoundError(f"Summary not found: {io_path}")
    with open(io_path, "r", encoding="utf-8") as f:
        s_io = json.load(f)

    # --- meta/ ---
    meta_dir = indices_dir / "meta"
    meta_keys_io = (
        "io_tweet_count", "io_user_count", "io_peak_day", "io_peak_day_count",
        "io_daily_mean", "io_daily_std", "io_engagement_gini_tweet", "io_engagement_gini_user",
        "io_engagement_per_tweet_mean", "io_engagement_per_tweet_median",
        "io_engagement_per_user", "io_top10_engagement_share",
        "io_hashtag_by_script", "io_tweet_by_script",
    )
    meta_io = {k: s_io.get(k) for k in meta_keys_io if s_io.get(k) is not None}
    if meta_io:
        _write_json(meta_dir, "io.json", meta_io)

    if CONTROL_SUMMARY_PATH.is_file():
        with open(CONTROL_SUMMARY_PATH, "r", encoding="utf-8") as f:
            s_control = json.load(f)
        meta_keys_c = [k.replace("io_", "control_") for k in meta_keys_io]
        meta_control = {k: s_control.get(k) for k in meta_keys_c if s_control.get(k) is not None}
        if meta_control:
            _write_json(meta_dir, "control.json", meta_control)
    else:
        s_control = None

    # --- hashtags/ ---
    ht_dir = indices_dir / "hashtags"
    ht = s_io.get("io_top_hashtags") or {}
    _write_json(ht_dir, "count_io.json", [{"hashtag": k, "count": v} for k, v in ht.items()])
    eng = s_io.get("io_hashtag_engagement") or []
    _write_json(ht_dir, "engagement_io.json", eng)
    if s_control:
        ht_c = s_control.get("control_top_hashtags") or {}
        _write_json(ht_dir, "count_control.json", [{"hashtag": k, "count": v} for k, v in ht_c.items()])
        eng_c = s_control.get("control_hashtag_engagement") or []
        _write_json(ht_dir, "engagement_control.json", eng_c)

    # --- hashtag_pairs/ ---
    pairs_dir = indices_dir / "hashtag_pairs"
    pairs_io = s_io.get("io_top_hashtag_pairs") or []
    _write_json(pairs_dir, "io.json", pairs_io)
    if s_control:
        _write_json(pairs_dir, "control.json", s_control.get("control_top_hashtag_pairs") or [])

    # --- domains/ ---
    dom_dir = indices_dir / "domains"
    dom = s_io.get("io_top_domains") or {}
    _write_json(dom_dir, "io.json", [{"domain": k, "count": v} for k, v in dom.items()])
    if s_control:
        dom_c = s_control.get("control_top_domains") or {}
        _write_json(dom_dir, "control.json", [{"domain": k, "count": v} for k, v in dom_c.items()])

    # --- power_users/ ---
    pu_dir = indices_dir / "power_users"
    pu_io = s_io.get("io_power_users") or []
    _write_json(pu_dir, "io.json", pu_io)
    if s_control:
        _write_json(pu_dir, "control.json", s_control.get("control_power_users") or [])

    # --- narrative/ ---
    narr_dir = indices_dir / "narrative"
    overview_path = DATA_DIR / "eda_narrative_overview.json"
    if overview_path.is_file():
        with open(overview_path, "r", encoding="utf-8") as f:
            overview = json.load(f)
        narratives = {k: (v.strip() if isinstance(v, str) else v) for k, v in overview.items() if v}
    else:
        narratives = {"io": (s_io.get("io_narrative") or "").strip() or None}
        if s_control:
            narratives["control"] = (s_control.get("control_narrative") or "").strip() or None
    out = {k: v for k, v in narratives.items() if v}
    if not out:
        out = {"note": "Narrative not yet generated. Run python run_eda.py then re-index.", "io": "Not generated.", "control": "Not generated.", "connections": "Not generated."}
    _write_json(narr_dir, "full.json", out)

    overview_prose = {}
    if overview_path.is_file():
        with open(overview_path, "r", encoding="utf-8") as f:
            _ov = json.load(f)
        overview_prose = {k: _ov.get(k) for k in ("io", "control", "connections") if _ov.get(k)}
    if not overview_prose:
        overview_prose = {k: out.get(k) for k in ("io", "control", "connections") if out.get(k)}
    _write_json(narr_dir, "overview.json", overview_prose)

    themes_path = DATA_DIR / "eda_narrative_themes.json"
    if themes_path.is_file():
        with open(themes_path, "r", encoding="utf-8") as f:
            themes_data = json.load(f)
        _write_json(narr_dir, "themes_more_io.json", themes_data.get("themes_more_pushed_by_io", []))
        _write_json(narr_dir, "themes_more_control.json", themes_data.get("themes_more_pushed_by_control", []))
    else:
        if overview_path.is_file():
            themes_io = overview.get("narratives_more_pushed_by_io") or overview.get("narratives_more_pushed_by_io_preview") or []
            themes_c = overview.get("narratives_more_pushed_by_control") or overview.get("narratives_more_pushed_by_control_preview") or []
            if themes_io:
                _write_json(narr_dir, "themes_more_io.json", themes_io)
            if themes_c:
                _write_json(narr_dir, "themes_more_control.json", themes_c)

    phrases_path = DATA_DIR / "eda_narrative_phrases.json"
    PHRASES_ALL_TOP = 150  # keep phrases_all.json small (summary only)
    if phrases_path.is_file():
        with open(phrases_path, "r", encoding="utf-8") as f:
            phrases_data = json.load(f)
        _write_json(narr_dir, "phrases_io.json", phrases_data.get("top_phrases_io", []))
        _write_json(narr_dir, "phrases_control.json", phrases_data.get("top_phrases_control", []))
        _write_json(narr_dir, "phrases_more_io.json", phrases_data.get("phrases_more_pushed_by_io", []))
        _write_json(narr_dir, "phrases_more_control.json", phrases_data.get("phrases_more_pushed_by_control", []))
        # phrases_all.json: summary only (top N per key) to avoid huge files
        all_summary = {
            "top_phrases_io": (phrases_data.get("top_phrases_io") or [])[:PHRASES_ALL_TOP],
            "top_phrases_control": (phrases_data.get("top_phrases_control") or [])[:PHRASES_ALL_TOP],
            "phrases_more_pushed_by_io": (phrases_data.get("phrases_more_pushed_by_io") or [])[:PHRASES_ALL_TOP],
            "phrases_more_pushed_by_control": (phrases_data.get("phrases_more_pushed_by_control") or [])[:PHRASES_ALL_TOP],
            "note": f"Top {PHRASES_ALL_TOP} per list. Full lists in phrases_io.json, phrases_more_io.json, etc.",
        }
        _write_json(narr_dir, "phrases_all.json", all_summary)

    graph_path = DATA_DIR / "eda_narrative_graph.json"
    if graph_path.is_file():
        with open(graph_path, "r", encoding="utf-8") as f:
            graph_data = json.load(f)
        _write_json(narr_dir, "graph.json", graph_data)

    # --- manifest at root (describes tree) ---
    manifest = {
        "description": "DotNex EDA memory — tree layout. Use 'cat <path>' e.g. cat narrative/phrases_io.json",
        "tree": {
            "meta/": "IO and control metadata (tweet count, engagement Gini, script, etc.). Files: io.json, control.json",
            "hashtags/": "Hashtag counts and engagement. Files: count_io.json, count_control.json, engagement_io.json, engagement_control.json",
            "hashtag_pairs/": "Co-occurring hashtag pairs. Files: io.json, control.json",
            "domains/": "Top shared domains (URLs). Files: io.json, control.json",
            "power_users/": "Top accounts by engagement. Files: io.json, control.json",
            "narrative/": "Narrative prose, themes, phrases (from tweet text). Files: full.json, overview.json, themes_more_io.json, themes_more_control.json, phrases_io.json, phrases_control.json, phrases_more_io.json, phrases_more_control.json, phrases_all.json, graph.json",
        },
        "paths": [
            "meta/io.json", "meta/control.json",
            "hashtags/count_io.json", "hashtags/count_control.json", "hashtags/engagement_io.json", "hashtags/engagement_control.json",
            "hashtag_pairs/io.json", "hashtag_pairs/control.json",
            "domains/io.json", "domains/control.json",
            "power_users/io.json", "power_users/control.json",
            "narrative/full.json", "narrative/overview.json", "narrative/themes_more_io.json", "narrative/themes_more_control.json",
            "narrative/phrases_io.json", "narrative/phrases_control.json", "narrative/phrases_more_io.json", "narrative/phrases_more_control.json",
            "narrative/phrases_all.json", "narrative/graph.json",
        ],
        "usage": "TOOL: ls — list top-level folders. TOOL: ld narrative — list narrative/*. TOOL: cat narrative/phrases_io.json — read file. Full content, no sampling.",
    }
    _write_json(indices_dir, "manifest.json", manifest)

    # Remove stale flat index files (tree layout only: meta/, hashtags/, narrative/, etc.)
    stale_flat = [
        "narrative_graph.json", "narrative.json", "meta.json", "meta_control.json",
        "hashtags_count.json", "hashtags_count_control.json", "hashtags_engagement.json", "hashtags_engagement_control.json",
        "hashtag_pairs.json", "hashtag_pairs_control.json", "domains.json", "domains_control.json",
        "power_users.json", "power_users_control.json",
    ]
    for name in stale_flat:
        p = indices_dir / name
        if p.is_file():
            try:
                p.unlink()
            except OSError:
                pass

    return list(indices_dir.iterdir())


if __name__ == "__main__":
    run_indexer()
    print("Indexed (tree):", INDICES_DIR)
    if CONTROL_SUMMARY_PATH.is_file():
        print("  (IO + Control)")
    else:
        print("  (IO only)")
