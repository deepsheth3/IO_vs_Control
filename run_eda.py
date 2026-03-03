#!/usr/bin/env python3
"""
Standalone EDA: load IO and control tweets, compute summary + series for both, write all figures.
Run: python run_eda.py
Output:
  data/io_eda_summary.json, data/io_eda_series.json
  data/control_eda_summary.json, data/control_eda_series.json
  figures/*_io.png, figures/*_control.png (all graphs for both groups).
"""
import os
import json
import pickle
from pathlib import Path
from collections import Counter
from urllib.parse import urlparse
from itertools import combinations

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

import math
import re

from eda_utils import setup_cjk_font, gini_coefficient, script_label


def _json_sanitize(obj):
    """Replace non-finite floats (inf, nan) so JSON serialization never writes Infinity/NaN."""
    if isinstance(obj, dict):
        return {k: _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_sanitize(v) for v in obj]
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return 999.0 if obj > 0 else -999.0
    return obj

DATA_DIR = Path(__file__).resolve().parent / "data"
FIG_DIR = Path(__file__).resolve().parent / "figures"
for _ in (DATA_DIR, FIG_DIR):
    _.mkdir(parents=True, exist_ok=True)

TWITTER_EPOCH_MS = 1288834974657

# Figure base names (suffix _io / _control will be added)
FIGURE_BASES = [
    "tweet_volume",
    "top_hashtags_count",
    "top_hashtags_engagement",
    "top_hashtag_pairs",
    "top_domains",
    "top_power_users",
]


def _barh(labels, values, title, xlabel, out_path, *, figsize=(10, 6), value_fmt="{:,.0f}"):
    plt.figure(figsize=figsize)
    pairs = list(zip(labels, values))
    pairs.reverse()
    plt.barh([p[0] for p in pairs], [p[1] for p in pairs])
    plt.title(title)
    plt.xlabel(xlabel)
    for i, v in enumerate([p[1] for p in pairs]):
        plt.text(v, i, f"  {value_fmt.format(v)}", va="center", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close("all")


def _add_tweet_date(df: pd.DataFrame) -> None:
    if "tweet_date" in df.columns or "tweetid" not in df.columns:
        return
    tid = pd.to_numeric(df["tweetid"], errors="coerce")
    arr = tid.to_numpy(dtype=np.float64)
    valid = np.isfinite(arr)
    ts_sec = np.full(len(arr), np.nan, dtype=np.float64)
    ts_sec[valid] = ((arr[valid].astype(np.int64) >> 22) + TWITTER_EPOCH_MS) / 1000.0
    df["tweet_date"] = pd.to_datetime(ts_sec, unit="s", errors="coerce")


def _flat_hashtags(ht):
    if ht is None or (isinstance(ht, float) and pd.isna(ht)):
        return []
    if isinstance(ht, list):
        return [str(h).strip() for h in ht if h and str(h).upper() != "RT"]
    return [str(ht).strip()] if ht else []


def _engagement_series(df: pd.DataFrame) -> pd.Series:
    """Likes + retweets; supports like_count/favorite_count and retweet_count."""
    like_col = "like_count" if "like_count" in df.columns else "favorite_count" if "favorite_count" in df.columns else None
    rt_col = "retweet_count" if "retweet_count" in df.columns else None
    if like_col and rt_col:
        return df[like_col].fillna(0) + df[rt_col].fillna(0)
    if like_col:
        return df[like_col].fillna(0)
    if rt_col:
        return df[rt_col].fillna(0)
    return pd.Series(0, index=df.index)


def _url_column_name(df: pd.DataFrame) -> str | None:
    """Prefer columns that hold expanded/extended URLs so EDA is on full destination URLs, not short links."""
    # Prefer expanded/extended URL columns first, then entities (which we parse for expanded_url), then raw urls
    for name in ("expanded_urls", "extended_urls", "expanded_url", "extended_url", "entities", "urls", "url"):
        if name in df.columns:
            return name
    return None


def _expanded_url_from_dict(d: dict) -> str | None:
    """Get the expanded/extended URL from a per-URL dict (prefer long form over t.co short link)."""
    if not isinstance(d, dict):
        return None
    # Prefer expanded/extended form; fall back to short url only if no long form
    u = d.get("expanded_url") or d.get("extended_url") or d.get("unwound_url") or d.get("url")
    return u if u and isinstance(u, str) and u.strip() else None


def _extract_url_strings(val) -> list[str]:
    """From a cell value, return list of URL strings. Prefers expanded_url/extended_url over short urls for EDA."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    if isinstance(val, str):
        val = val.strip()
        if val.startswith("http://") or val.startswith("https://"):
            return [val]
        if val and not val.isspace():
            return [val if "://" in val else "https://" + val]
        return []
    if isinstance(val, dict):
        # entities = {"urls": [{"expanded_url": "...", "url": "t.co/..."}]}
        if "urls" in val and isinstance(val["urls"], list):
            return _extract_url_strings(val["urls"])
        u = _expanded_url_from_dict(val)
        return [u] if u else []
    if isinstance(val, list):
        out = []
        for item in val:
            if isinstance(item, str) and (item.startswith("http") or "://" in item):
                out.append(item.strip())
            elif isinstance(item, str) and item.strip():
                out.append(("https://" + item) if "://" not in item else item.strip())
            elif isinstance(item, dict):
                u = _expanded_url_from_dict(item)
                if u:
                    out.append(u.strip())
            elif item is not None and not (isinstance(item, float) and pd.isna(item)):
                out.append(str(item).strip())
        return [x for x in out if x]
    return []


def _url_to_domain(url_str: str) -> str:
    """Normalize URL string to domain (no www)."""
    try:
        s = url_str.strip()
        if not s or "://" not in s:
            s = "https://" + s
        parsed = urlparse(s)
        d = (parsed.netloc or parsed.path or "").strip()
        if d:
            return d.replace("www.", "").lower()
    except Exception:
        pass
    return ""


def _flat_urls(urls) -> list[str]:
    """From URL cell value, return list of normalized domains (processed first)."""
    raw = _extract_url_strings(urls)
    out = []
    for u in raw:
        d = _url_to_domain(u)
        if d and d not in ("", "nan"):
            out.append(d)
    return out


def _build_narrative(summary: dict, prefix: str, label: str) -> str:
    """Build a short narrative paragraph from summary metrics."""
    n_tweets = summary.get(f"{prefix}tweet_count") or 0
    n_users = summary.get(f"{prefix}user_count") or 0
    peak_day = summary.get(f"{prefix}peak_day") or "—"
    peak_count = summary.get(f"{prefix}peak_day_count") or 0
    top_ht = summary.get(f"{prefix}top_hashtags") or {}
    top_ht_names = list(top_ht.keys())[:5]
    gini_t = summary.get(f"{prefix}engagement_gini_tweet")
    gini_u = summary.get(f"{prefix}engagement_gini_user")
    eng_per_tweet = summary.get(f"{prefix}engagement_per_tweet_mean")
    top10_share = summary.get(f"{prefix}top10_engagement_share")
    ht_script = summary.get(f"{prefix}hashtag_by_script") or {}
    tweet_script = summary.get(f"{prefix}tweet_by_script") or {}

    parts = [
        f"The {label} dataset contains {n_tweets:,} tweets from {n_users:,} unique accounts."
    ]
    if peak_day and peak_day != "—":
        parts.append(f" Peak activity was on {peak_day} with {peak_count:,} tweets.")
    if top_ht_names:
        parts.append(f" Top hashtags by count include: {', '.join(top_ht_names)}.")
    if ht_script and (ht_script.get("cjk", 0) or ht_script.get("latin", 0)):
        parts.append(
            f" Hashtag mentions are {ht_script.get('cjk', 0):,} CJK and {ht_script.get('latin', 0):,} Latin."
        )
    if tweet_script and (tweet_script.get("cjk", 0) or tweet_script.get("latin", 0)):
        parts.append(
            f" Tweets by script: {tweet_script.get('cjk', 0):,} CJK, {tweet_script.get('latin', 0):,} Latin."
        )
    if eng_per_tweet is not None:
        parts.append(f" Mean engagement per tweet is {eng_per_tweet:.2f}.")
    if gini_t is not None:
        parts.append(f" Engagement concentration (Gini) is {gini_t:.3f} at tweet level and {gini_u or 0:.3f} at user level.")
    if top10_share is not None:
        parts.append(f" The top 10 accounts account for {top10_share:.1%} of total engagement.")
    return " ".join(parts).strip()


def _build_connections_narrative(summary_io: dict, summary_control: dict) -> str:
    """Build a narrative that explains both datasets and the connections between them."""
    io_t = summary_io.get("io_tweet_count") or 0
    io_u = summary_io.get("io_user_count") or 0
    c_t = summary_control.get("control_tweet_count") or 0
    c_u = summary_control.get("control_user_count") or 0
    io_gini_t = summary_io.get("io_engagement_gini_tweet")
    io_gini_u = summary_io.get("io_engagement_gini_user")
    c_gini_t = summary_control.get("control_engagement_gini_tweet")
    c_gini_u = summary_control.get("control_engagement_gini_user")
    io_eng = summary_io.get("io_engagement_per_tweet_mean")
    c_eng = summary_control.get("control_engagement_per_tweet_mean")
    io_top10 = summary_io.get("io_top10_engagement_share")
    c_top10 = summary_control.get("control_top10_engagement_share")
    io_ht = list((summary_io.get("io_top_hashtags") or {}).keys())[:5]
    c_ht = list((summary_control.get("control_top_hashtags") or {}).keys())[:5]
    io_script = summary_io.get("io_hashtag_by_script") or {}
    c_script = summary_control.get("control_hashtag_by_script") or {}

    parts = [
        "**Scale and scope.** The IO (influence operation) dataset has "
        f"{io_t:,} tweets from {io_u:,} accounts; the control dataset has {c_t:,} tweets from {c_u:,} accounts."
    ]
    if io_t and c_t:
        ratio = io_t / c_t if c_t else 0
        parts.append(
            f" IO volume is {ratio:.2f}x the control. Both represent the same time window and are comparable for contrast."
        )
    parts.append(
        " **Engagement.** IO and control differ in how engagement is distributed: "
    )
    if io_gini_t is not None and c_gini_t is not None:
        parts.append(
            f"tweet-level Gini is {io_gini_t:.3f} (IO) vs {c_gini_t:.3f} (control); "
        )
    if io_gini_u is not None and c_gini_u is not None:
        parts.append(
            f"user-level Gini is {io_gini_u:.3f} (IO) vs {c_gini_u:.3f} (control). "
        )
    if io_eng is not None and c_eng is not None:
        parts.append(
            f"Mean engagement per tweet is {io_eng:.2f} (IO) vs {c_eng:.2f} (control). "
        )
    if io_top10 is not None and c_top10 is not None:
        parts.append(
            f"Top-10 user share of engagement is {io_top10:.1%} (IO) vs {c_top10:.1%} (control). "
        )
    parts.append(
        "**Hashtags and script.** IO top hashtags by count include "
        f"{', '.join(io_ht) if io_ht else '—'}; control top hashtags include "
        f"{', '.join(c_ht) if c_ht else '—'}. "
    )
    if io_script and c_script:
        io_cjk = io_script.get("cjk", 0) or 0
        io_lat = io_script.get("latin", 0) or 0
        c_cjk = c_script.get("cjk", 0) or 0
        c_lat = c_script.get("latin", 0) or 0
        parts.append(
            f"Hashtag script mix: IO has {io_cjk:,} CJK and {io_lat:,} Latin mentions; "
            f"control has {c_cjk:,} CJK and {c_lat:,} Latin. "
        )
    parts.append(
        "**Connection.** Comparing IO to control reveals differences in volume, concentration of engagement, "
        "and topical focus (hashtags and linked domains). Use the per-dataset narratives and indices for detail."
    )
    return " ".join(parts).strip()


def _build_connections_narrative_with_themes(
    summary_io: dict,
    summary_control: dict,
    more_pushed_io: list,
    more_pushed_control: list,
    more_pushed_phrases_io: list | None = None,
    more_pushed_phrases_control: list | None = None,
) -> str:
    """Build connections narrative and append themes/phrases more pushed by IO vs control (from tweet text)."""
    base = _build_connections_narrative(summary_io, summary_control)
    parts = [base]
    if more_pushed_io or more_pushed_control:
        parts.append(
            " **Narratives from tweet text (terms).** Themes that appear relatively more in IO than in control "
            '(i.e. "more pushed by the IO") include: '
        )
        if more_pushed_io:
            top_io = [x["term"].replace("_", " ") for x in more_pushed_io[:15]]
            parts.append(", ".join(top_io) + ". ")
        if more_pushed_control:
            parts.append(
                "Themes more pushed by the control include: "
            )
            top_c = [x["term"].replace("_", " ") for x in more_pushed_control[:15]]
            parts.append(", ".join(top_c) + ". ")
    if more_pushed_phrases_io or more_pushed_phrases_control:
        parts.append(
            " **Narrative phrases (multi-word).** Phrase-level analysis of tweet content: "
        )
        if more_pushed_phrases_io:
            sample_io = [x["phrase"] for x in (more_pushed_phrases_io or [])[:10]]
            parts.append('Phrases more pushed by IO (examples): "' + '"; "'.join(sample_io) + '". ')
        if more_pushed_phrases_control:
            sample_c = [x["phrase"] for x in (more_pushed_phrases_control or [])[:10]]
            parts.append('Phrases more pushed by control (examples): "' + '"; "'.join(sample_c) + '". ')
    return " ".join(parts).strip()


# Stopwords for narrative term extraction (English + common)
_NARR_STOP = frozenset(
    "the a an and or but in on at to for of with by from as is was are were been be have has had do does did will would could should may might must can shall ought i you he she it we they what which who whom this that these those rt http https com co www".split()
)


def _tweet_text_column(df: pd.DataFrame):
    """Return name of tweet text column (tweet_text, text, or full_text)."""
    for col in ("tweet_text", "text", "full_text"):
        if col in df.columns:
            return col
    return None


def _clean_tweet_text(s: str) -> str:
    """Lowercase, strip URLs and @mentions, keep words for theme extraction."""
    if not s or not isinstance(s, str):
        return ""
    s = s.lower().strip()
    s = re.sub(r"https?://\S+", " ", s)
    s = re.sub(r"@\w+", " ", s)
    s = re.sub(r"[^\w\s\u4e00-\u9fff\u3400-\u4dbf\uac00-\ud7af]", " ", s)  # keep letters, digits, CJK
    return s


def _extract_themes_from_tweets(df: pd.DataFrame, sample_n: int | None = None) -> Counter:
    """Extract word and bigram counts from tweet text. Uses full data unless sample_n is set."""
    col = _tweet_text_column(df)
    if col is None:
        return Counter()
    texts = df[col].dropna().astype(str)
    if sample_n is not None and len(texts) > sample_n:
        texts = texts.sample(n=sample_n, random_state=42)
    word_counts = Counter()
    for t in texts:
        s = _clean_tweet_text(t)
        words = [w for w in s.split() if len(w) > 1 and w not in _NARR_STOP]
        for w in words:
            word_counts[w] += 1
        for i in range(len(words) - 1):
            bigram = f"{words[i]}_{words[i+1]}"
            word_counts[bigram] += 1
    return word_counts


def _extract_phrases_from_tweets(
    df: pd.DataFrame,
    sample_n: int | None = None,
    min_phrase_freq: int = 3,
    min_n: int = 3,
    max_n: int = 6,
    chunk_size: int = 100000,
) -> Counter:
    """Extract multi-word phrases (n-grams) from tweet text. Full data by default; optional chunk_size for memory."""
    col = _tweet_text_column(df)
    if col is None:
        return Counter()
    texts = df[col].dropna().astype(str)
    if sample_n is not None and len(texts) > sample_n:
        texts = texts.sample(n=sample_n, random_state=42)
    phrase_counts: Counter = Counter()
    n_rows = len(texts)
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        chunk = texts.iloc[start:end]
        for t in chunk:
            s = _clean_tweet_text(t)
            words = [w for w in s.split() if w and (len(w) > 1 or not w.isascii()) and w not in _NARR_STOP]
            for n in range(min_n, min(max_n + 1, len(words) + 1)):
                for i in range(len(words) - n + 1):
                    phrase = " ".join(words[i : i + n])
                    if len(phrase) < 10:
                        continue
                    phrase_counts[phrase] += 1
    return Counter({p: c for p, c in phrase_counts.items() if c >= min_phrase_freq})


def _narratives_more_pushed(
    io_counts: Counter, control_counts: Counter, min_io_count: int = 50, min_ratio: float = 1.5
) -> tuple[list[dict], list[dict]]:
    """Compare theme frequencies; return (more in IO, more in control)."""
    io_total = sum(io_counts.values()) or 1
    c_total = sum(control_counts.values()) or 1
    all_terms = set(io_counts) | set(control_counts)
    more_io = []
    more_control = []
    for term in all_terms:
        io_c = io_counts.get(term, 0)
        c_c = control_counts.get(term, 0)
        if io_c < min_io_count and c_c < min_io_count:
            continue
        io_pct = io_c / io_total
        c_pct = c_c / c_total
        if c_pct <= 0:
            if io_c >= min_io_count:
                more_io.append({"term": term, "io_count": io_c, "control_count": c_c, "ratio": 999.0})  # IO-only term
            continue
        ratio = io_pct / c_pct
        if ratio >= min_ratio and io_c >= min_io_count:
            more_io.append({"term": term, "io_count": io_c, "control_count": c_c, "ratio": round(ratio, 2)})
        elif ratio > 0 and ratio <= 1 / min_ratio and c_c >= min_io_count:
            more_control.append({"term": term, "io_count": io_c, "control_count": c_c, "ratio": round(1 / ratio, 2)})
    more_io.sort(key=lambda x: (x["ratio"], x["io_count"]), reverse=True)
    more_control.sort(key=lambda x: (x["ratio"], x["control_count"]), reverse=True)
    return more_io, more_control  # no cap; caller may slice


def _phrases_more_pushed(
    io_phrases: Counter, control_phrases: Counter, min_count: int = 5, min_ratio: float = 1.5
) -> tuple[list[dict], list[dict]]:
    """Compare phrase frequencies; return (phrases more in IO, phrases more in control)."""
    io_total = sum(io_phrases.values()) or 1
    c_total = sum(control_phrases.values()) or 1
    all_phrases = set(io_phrases) | set(control_phrases)
    more_io = []
    more_control = []
    for phrase in all_phrases:
        io_c = io_phrases.get(phrase, 0)
        c_c = control_phrases.get(phrase, 0)
        if io_c < min_count and c_c < min_count:
            continue
        io_pct = io_c / io_total
        c_pct = c_c / c_total
        if c_pct <= 0:
            if io_c >= min_count:
                more_io.append({"phrase": phrase, "io_count": io_c, "control_count": c_c, "ratio": 999.0})
            continue
        ratio = io_pct / c_pct
        if ratio >= min_ratio and io_c >= min_count:
            more_io.append({"phrase": phrase, "io_count": io_c, "control_count": c_c, "ratio": round(ratio, 2)})
        elif ratio > 0 and ratio <= 1 / min_ratio and c_c >= min_count:
            more_control.append({"phrase": phrase, "io_count": io_c, "control_count": c_c, "ratio": round(1 / ratio, 2)})
    more_io.sort(key=lambda x: (x["ratio"], x["io_count"]), reverse=True)
    more_control.sort(key=lambda x: (x["ratio"], x["control_count"]), reverse=True)
    return more_io, more_control


def _extract_narrative_terms(text: str, top_n: int = 10) -> list[str]:
    """Extract top key terms from narrative text for EDA (simple word tokenize, no stopwords)."""
    if not text or not isinstance(text, str):
        return []
    clean = re.sub(r"\*\*?|#|\.|,|;|:|\?|!|\(|\)", " ", text.lower())
    words = [w for w in clean.split() if len(w) > 2 and w not in _NARR_STOP and w.isalnum()]
    counts = Counter(words)
    return [word for word, _ in counts.most_common(top_n)]


def _build_and_draw_narrative_graph(overview: dict, data_dir: Path, fig_dir: Path) -> dict:
    """
    Build nodes and edges between narratives; add key terms from prose and top themes from preview.
    Returns graph dict with nodes and edges for JSON. Only uses string values from overview.
    """
    import networkx as nx

    nodes = [{"id": "IO", "label": "IO narrative", "type": "narrative"}]
    edges = []
    has_control = isinstance(overview.get("control"), str) and overview.get("control", "").strip()
    if has_control:
        nodes.append({"id": "Control", "label": "Control narrative", "type": "narrative"})
        edges.append({"source": "IO", "target": "Control", "label": "compared with"})
    nodes.append({"id": "Connections", "label": "Connections", "type": "narrative"})
    edges.append({"source": "Connections", "target": "IO", "label": "summarizes"})
    if has_control:
        edges.append({"source": "Connections", "target": "Control", "label": "summarizes"})

    # Key terms from prose (only string values)
    term_to_narrative = {}
    for key, label in [("io", "IO"), ("control", "Control"), ("connections", "Connections")]:
        text = overview.get(key)
        if not isinstance(text, str) or not text.strip():
            continue
        terms = _extract_narrative_terms(text, top_n=8)
        for t in terms:
            if t not in term_to_narrative:
                term_to_narrative[t] = []
            term_to_narrative[t].append(label)
    shared_terms = [t for t, narrs in term_to_narrative.items() if len(narrs) >= 2]
    for term in shared_terms[:10]:
        nodes.append({"id": f"term:{term}", "label": term, "type": "term"})
        for n in term_to_narrative[term]:
            edges.append({"source": f"term:{term}", "target": n, "label": "appears in"})

    # Top themes from preview (more pushed by IO / by control) as theme nodes
    for preview_key, target_id, node_type in [
        ("narratives_more_pushed_by_io_preview", "IO", "theme_io"),
        ("narratives_more_pushed_by_control_preview", "Control", "theme_control"),
    ]:
        preview = overview.get(preview_key)
        if not isinstance(preview, list) or target_id not in [n["id"] for n in nodes]:
            continue
        for i, item in enumerate(preview[:5]):
            if isinstance(item, dict) and "term" in item:
                term = str(item["term"]).replace("_", " ").strip()
            elif isinstance(item, dict) and "phrase" in item:
                term = str(item["phrase"])[:40]
            else:
                continue
            if not term:
                continue
            tid = f"theme:{node_type}:{i}"
            nodes.append({"id": tid, "label": term[:30], "type": "theme"})
            edges.append({"source": tid, "target": target_id, "label": "pushed by"})

    graph_data = {"nodes": nodes, "edges": edges}
    with open(data_dir / "eda_narrative_graph.json", "w", encoding="utf-8") as f:
        json.dump(graph_data, f, indent=2, ensure_ascii=False)

    # Draw with networkx: clearer layout and styling
    G = nx.DiGraph()
    for n in nodes:
        G.add_node(n["id"], label=n["label"], node_type=n["type"])
    for e in edges:
        G.add_edge(e["source"], e["target"], label=e["label"])

    try:
        pos = nx.spring_layout(G, k=2.0, seed=42, iterations=100)
    except Exception:
        pos = nx.circular_layout(G)
    plt.figure(figsize=(11, 9))
    narr_ids = [n["id"] for n in nodes if n["type"] == "narrative"]
    term_ids = [n["id"] for n in nodes if n["type"] == "term"]
    theme_ids = [n["id"] for n in nodes if n["type"] == "theme"]
    nx.draw_networkx_nodes(G, pos, nodelist=narr_ids, node_color="steelblue", node_size=2500, alpha=0.95)
    nx.draw_networkx_nodes(G, pos, nodelist=term_ids, node_color="wheat", node_size=900, alpha=0.9)
    nx.draw_networkx_nodes(G, pos, nodelist=theme_ids, node_color="lightgreen", node_size=700, alpha=0.9)
    labels = {n["id"]: n["label"] for n in nodes}
    nx.draw_networkx_labels(G, pos, labels, font_size=8, font_weight="bold")
    nx.draw_networkx_edges(G, pos, edge_color="gray", arrows=True, arrowsize=18)
    edge_labels = {(e["source"], e["target"]): e["label"] for e in edges}
    nx.draw_networkx_edge_labels(G, pos, edge_labels, font_size=7)
    plt.title("Narrative connections: IO, Control, Connections and key themes")
    plt.axis("off")
    plt.tight_layout()
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_dir / "narrative_connections_graph.png", dpi=150, bbox_inches="tight")
    plt.close("all")
    return graph_data


class NumpyEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, (np.integer, np.int64, np.int32)):
            return int(obj)
        if isinstance(obj, (np.floating, np.float64, np.float32)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def run_eda_for_group(df: pd.DataFrame, group: str, fig_dir: Path | None = None) -> tuple[dict, dict]:
    """Run full EDA on df. group is 'io' or 'control'. Returns (summary, series)."""
    out_dir = (fig_dir or FIG_DIR).resolve()
    prefix = "io_" if group == "io" else "control_"
    label = "IO" if group == "io" else "Control"
    suffix = f"_{group}"

    _add_tweet_date(df)

    # ----- URLs processed first: use expanded/extended URLs for domain EDA (not short t.co links) -----
    url_col = _url_column_name(df)
    if url_col is not None:
        df["_url_list"] = df[url_col].apply(_flat_urls)  # domains from expanded_url / extended_url when present
    else:
        df["_url_list"] = df.apply(lambda r: [], axis=1)  # empty list per row if no URL column

    n_users = int(df["userid"].nunique())

    # ----- Time series -----
    d = df.dropna(subset=["tweet_date"]).copy()
    d["date"] = d["tweet_date"].dt.date
    daily = d.groupby("date").size().sort_index()
    daily_mean = float(daily.mean()) if len(daily) else 0
    daily_std = float(daily.std()) if len(daily) else 0
    peak_day = str(daily.idxmax()) if len(daily) else None
    peak_count = int(daily.max()) if len(daily) else 0
    rolling_win = 7
    rolling = daily.rolling(window=rolling_win, min_periods=1).mean()
    burst_dates = []
    if len(daily) and daily_std > 0:
        z = (daily - rolling).fillna(0) / daily_std
        burst_dates = [str(d) for d in daily.index[z >= 2.0].tolist()]

    series = {
        "daily_counts": [{"date": str(d), "count": int(c)} for d, c in daily.items()],
        "rolling_mean_7": [float(x) for x in rolling.tolist()],
        "burst_dates": burst_dates,
    }

    # Figure: tweet volume
    fig, ax = plt.subplots(figsize=(12, 4))
    x_vals = range(len(daily))
    ax.plot(x_vals, daily.values, label="Daily volume", alpha=0.8)
    ax.plot(x_vals, rolling.values, label=f"Rolling mean ({rolling_win}d)", color="C1")
    burst_set = set(burst_dates)
    burst_x = [i for i, d in enumerate(daily.index) if str(d)[:10] in burst_set or str(d) in burst_set]
    if burst_x:
        ax.scatter(burst_x, daily.iloc[burst_x].values, color="red", s=30, alpha=0.7, label="Burst days", zorder=5)
    ax.set_xticks(x_vals[:: max(1, len(x_vals) // 15)])
    ax.set_xticklabels([str(daily.index[i]) for i in range(0, len(daily), max(1, len(daily) // 15))], rotation=45)
    ax.set_title(f"{label} tweet volume over time (with trend and burst days)")
    ax.legend()
    ax.set_xlabel("Date")
    plt.tight_layout()
    plt.savefig(out_dir / f"tweet_volume{suffix}.png", dpi=150)
    plt.close("all")

    # ----- Hashtags -----
    df = df.copy()
    df["_ht_list"] = df["hashtags"].apply(_flat_hashtags)
    ht_flat = df["_ht_list"].explode().dropna().astype(str).str.strip()
    ht_flat = ht_flat[(ht_flat.str.upper() != "RT") & (ht_flat != "")]
    c_ht = ht_flat.value_counts()

    df["_eng"] = _engagement_series(df)
    expl = df[["_ht_list", "_eng"]].explode("_ht_list").rename(columns={"_ht_list": "hashtag"}).dropna(subset=["hashtag"])
    expl["hashtag"] = expl["hashtag"].astype(str).str.strip()
    expl = expl[(expl["hashtag"].str.upper() != "RT") & (expl["hashtag"] != "")]
    eng_ht = expl.groupby("hashtag", as_index=False)["_eng"].sum().sort_values("_eng", ascending=False).rename(columns={"_eng": "engagement"})

    pair_counts = Counter()
    for ht_list in df["_ht_list"]:
        ht_list = [h for h in ht_list if h and str(h).upper() != "RT"]
        for a, b in combinations(sorted(set(ht_list)), 2):
            pair_counts[(a, b)] += 1
    top_pairs = [{"hashtag1": a, "hashtag2": b, "count": c} for (a, b), c in pair_counts.most_common(30)]

    ht_by_script = {"cjk": 0, "latin": 0}
    top_cjk, top_latin = [], []
    for h, cnt in c_ht.head(100).items():
        lab = script_label(h)
        ht_by_script[lab] = ht_by_script.get(lab, 0) + cnt
        if lab == "cjk" and len(top_cjk) < 20:
            top_cjk.append({"hashtag": h, "count": int(cnt)})
        if lab == "latin" and len(top_latin) < 20:
            top_latin.append({"hashtag": h, "count": int(cnt)})

    text_col = "text" if "text" in df.columns else "full_text" if "full_text" in df.columns else None
    tweet_by_script = {"cjk": 0, "latin": 0}
    if text_col:
        for t in df[text_col].dropna().astype(str):
            tweet_by_script[script_label(t)] = tweet_by_script.get(script_label(t), 0) + 1

    _barh(
        list(c_ht.head(15).index),
        c_ht.head(15).values.tolist(),
        f"Top hashtags by count ({label} dataset)",
        "Count",
        out_dir / f"top_hashtags_count{suffix}.png",
    )
    _barh(
        eng_ht.head(12)["hashtag"].tolist(),
        eng_ht.head(12)["engagement"].tolist(),
        f"Top hashtags by engagement ({label} dataset)",
        "Engagement",
        out_dir / f"top_hashtags_engagement{suffix}.png",
        value_fmt="{:,.0f}",
    )
    if top_pairs:
        _barh(
            [f"{p['hashtag1']} + {p['hashtag2']}" for p in top_pairs[:12]],
            [p["count"] for p in top_pairs[:12]],
            f"Top hashtag co-occurring pairs ({label} dataset)",
            "Count",
            out_dir / f"top_hashtag_pairs{suffix}.png",
        )

    # ----- URLs / domains (already computed above) -----
    url_flat = df["_url_list"].explode().dropna()
    url_flat = url_flat[url_flat != ""]
    c_url = url_flat.value_counts()

    _barh(
        list(c_url.head(15).index),
        c_url.head(15).values.tolist(),
        f"Top linked domains ({label} dataset)",
        "Count",
        out_dir / f"top_domains{suffix}.png",
    )

    # ----- Engagement -----
    df["eng"] = _engagement_series(df)
    like_col = "like_count" if "like_count" in df.columns else "favorite_count" if "favorite_count" in df.columns else None
    rt_col = "retweet_count" if "retweet_count" in df.columns else None
    df["_likes"] = df[like_col].fillna(0) if like_col else 0
    df["_rts"] = df[rt_col].fillna(0) if rt_col else 0

    pw = (
        df.groupby(["userid", "user_screen_name"])
        .agg(eng=("eng", "sum"), likes=("_likes", "sum"), retweets=("_rts", "sum"))
        .reset_index()
        .sort_values("eng", ascending=False)
        .head(20)
    )
    # Figure: top accounts by engagement — divided into likes vs retweets (stacked bar)
    n_show = min(12, len(pw))
    if n_show > 0:
        has_breakdown = like_col and rt_col and (pw["likes"].sum() > 0 or pw["retweets"].sum() > 0)
        if has_breakdown:
            fig, ax = plt.subplots(figsize=(10, 6))
            y_pos = range(n_show)
            names = pw.head(n_show)["user_screen_name"].tolist()
            likes_vals = pw.head(n_show)["likes"].tolist()
            rts_vals = pw.head(n_show)["retweets"].tolist()
            ax.barh(y_pos, likes_vals, label="Likes", color="C0")
            ax.barh(y_pos, rts_vals, left=likes_vals, label="Retweets", color="C1")
            ax.set_yticks(y_pos)
            ax.set_yticklabels(names)
            ax.set_xlabel("Engagement (Likes + Retweets)")
            ax.set_title(f"Top accounts by engagement — Likes vs Retweets ({label} dataset)")
            ax.legend()
            plt.tight_layout()
            plt.savefig(out_dir / f"top_power_users{suffix}.png", dpi=150, bbox_inches="tight")
            plt.close("all")
        else:
            _barh(
                pw.head(n_show)["user_screen_name"].tolist(),
                pw.head(n_show)["eng"].tolist(),
                f"Top accounts by engagement ({label} dataset)",
                "Engagement",
                out_dir / f"top_power_users{suffix}.png",
                value_fmt="{:,.0f}",
            )

    total_eng = float(df["eng"].sum())
    gini_tweet = float(gini_coefficient(df["eng"].values.astype(float)))
    gini_user = float(gini_coefficient(df.groupby("userid")["eng"].sum().values))

    summary = {
        f"{prefix}tweet_count": len(df),
        f"{prefix}user_count": n_users,
        f"{prefix}top_hashtags": dict(c_ht.head(50)),
        f"{prefix}hashtag_engagement": eng_ht.head(30).to_dict("records") if not eng_ht.empty else [],
        f"{prefix}top_domains": dict(c_url.head(30)),
        f"{prefix}power_users": pw.head(20).to_dict("records"),
        f"{prefix}peak_day": peak_day,
        f"{prefix}peak_day_count": peak_count,
        f"{prefix}daily_mean": daily_mean,
        f"{prefix}daily_std": daily_std,
        f"{prefix}burst_dates": burst_dates,
        f"{prefix}engagement_gini_tweet": gini_tweet,
        f"{prefix}engagement_gini_user": gini_user,
        f"{prefix}engagement_per_tweet_mean": float(df["eng"].mean()),
        f"{prefix}engagement_per_tweet_median": float(df["eng"].median()),
        f"{prefix}engagement_per_user": total_eng / n_users if n_users else 0,
        f"{prefix}top10_engagement_share": float(pw.head(10)["eng"].sum() / total_eng) if total_eng > 0 else 0,
        f"{prefix}hashtag_by_script": ht_by_script,
        f"{prefix}tweet_by_script": tweet_by_script,
        f"{prefix}top_hashtags_cjk": top_cjk,
        f"{prefix}top_hashtags_latin": top_latin,
        f"{prefix}top_hashtag_pairs": top_pairs,
    }
    summary[f"{prefix}narrative"] = _build_narrative(summary, prefix, label)
    return summary, series


def run():
    global DATA_DIR, FIG_DIR
    DATA_DIR = Path(os.environ.get("DOTNEX_DATA_DIR", str(DATA_DIR))).resolve()
    FIG_DIR = Path(os.environ.get("DOTNEX_FIG_DIR", str(FIG_DIR))).resolve()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("DATA_DIR =", DATA_DIR)
    print("FIG_DIR  =", FIG_DIR, "(figures will be saved here)")
    setup_cjk_font()
    plt.rcParams["figure.figsize"] = (10, 6)
    sns.set_theme(style="whitegrid")

    def load_pkl(name):
        with open(DATA_DIR / name, "rb") as f:
            obj = pickle.load(f)
        return pd.DataFrame(obj) if not isinstance(obj, pd.DataFrame) else obj

    # ----- IO -----
    df_io = load_pkl("china_082019_1_tweets_io.pkl")
    print("IO shape:", df_io.shape)
    summary_io, series_io = run_eda_for_group(df_io, "io", fig_dir=FIG_DIR)
    with open(DATA_DIR / "io_eda_series.json", "w", encoding="utf-8") as f:
        json.dump(series_io, f, indent=2, ensure_ascii=False)
    with open(DATA_DIR / "io_eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_io, f, indent=2, cls=NumpyEncoder, ensure_ascii=False)
    print("  Saved io_eda_summary.json, io_eda_series.json, figures/*_io.png")

    # ----- Control -----
    try:
        df_control = load_pkl("china_082019_1_tweets_control.pkl")
    except FileNotFoundError:
        print("  Control PKL not found; skipping control EDA.")
        # Full data: themes and phrases from all IO tweet text (no sampling)
        print("  Extracting narrative themes from full IO tweet text...")
        io_themes_only = _extract_themes_from_tweets(df_io)
        top_io_terms = [{"term": t, "count": c} for t, c in io_themes_only.most_common(500)]
        print("  Extracting narrative phrases from full IO tweet text...")
        io_phrases_only = _extract_phrases_from_tweets(df_io, min_phrase_freq=3, min_n=3, max_n=6)
        top_io_phrases_only = [{"phrase": p, "count": c} for p, c in io_phrases_only.most_common(1000)]
        overview = {
            "io": summary_io.get("io_narrative", "").strip() or None,
            "control": None,
            "connections": "Only the IO (influence operation) dataset is present; no control to compare. Run EDA with control PKL for comparison and connections narrative.",
            "io_narrative_themes": top_io_terms,
            "io_narrative_phrases": top_io_phrases_only,
        }
        with open(DATA_DIR / "eda_narrative_phrases.json", "w", encoding="utf-8") as f:
            json.dump(_json_sanitize({"top_phrases_io": top_io_phrases_only}), f, indent=2, ensure_ascii=False)
        with open(DATA_DIR / "eda_narrative_overview.json", "w", encoding="utf-8") as f:
            json.dump(_json_sanitize(overview), f, indent=2, ensure_ascii=False)
        print("  Saved eda_narrative_overview.json (io only)")
        _build_and_draw_narrative_graph(overview, DATA_DIR, FIG_DIR)
        print("  Saved eda_narrative_graph.json, figures/narrative_connections_graph.png")
        try:
            pngs = sorted(FIG_DIR.glob("*.png"))
            if pngs:
                print("Done. Figures written to:", FIG_DIR)
        except Exception:
            pass
        return
    print("Control shape:", df_control.shape)
    summary_control, series_control = run_eda_for_group(df_control, "control", fig_dir=FIG_DIR)
    with open(DATA_DIR / "control_eda_series.json", "w", encoding="utf-8") as f:
        json.dump(series_control, f, indent=2, ensure_ascii=False)
    with open(DATA_DIR / "control_eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_control, f, indent=2, cls=NumpyEncoder, ensure_ascii=False)
    print("  Saved control_eda_summary.json, control_eda_series.json, figures/*_control.png")

    # Full data (no sampling): themes and phrases from all tweet text
    print("  Extracting narrative themes from full tweet text (IO)...")
    io_themes = _extract_themes_from_tweets(df_io)
    print("  Extracting narrative themes from full tweet text (control)...")
    control_themes = _extract_themes_from_tweets(df_control)
    more_pushed_io, more_pushed_control = _narratives_more_pushed(io_themes, control_themes, min_io_count=20, min_ratio=1.3)
    print("  Narratives more pushed by IO:", len(more_pushed_io), "| by control:", len(more_pushed_control))

    print("  Extracting narrative phrases from full tweet text (IO)...")
    io_phrases = _extract_phrases_from_tweets(df_io, min_phrase_freq=3, min_n=3, max_n=6)
    print("  Extracting narrative phrases from full tweet text (control)...")
    control_phrases = _extract_phrases_from_tweets(df_control, min_phrase_freq=3, min_n=3, max_n=6)
    more_phrases_io, more_phrases_control = _phrases_more_pushed(
        io_phrases, control_phrases, min_count=3, min_ratio=1.3
    )
    print("  Phrases more pushed by IO:", len(more_phrases_io), "| by control:", len(more_phrases_control))

    # Full-detail phrase artifact: no caps (agent gets everything)
    top_io_phrases = [{"phrase": p, "count": c} for p, c in io_phrases.most_common(2000)]
    top_control_phrases = [{"phrase": p, "count": c} for p, c in control_phrases.most_common(2000)]
    phrases_artifact = {
        "top_phrases_io": top_io_phrases,
        "top_phrases_control": top_control_phrases,
        "phrases_more_pushed_by_io": _json_sanitize(more_phrases_io),
        "phrases_more_pushed_by_control": _json_sanitize(more_phrases_control),
    }
    with open(DATA_DIR / "eda_narrative_phrases.json", "w", encoding="utf-8") as f:
        json.dump(phrases_artifact, f, indent=2, ensure_ascii=False)
    print("  Saved eda_narrative_phrases.json (full lists, no sampling)")

    # Full theme lists for indices (no cap)
    themes_artifact = {
        "themes_more_pushed_by_io": _json_sanitize(more_pushed_io),
        "themes_more_pushed_by_control": _json_sanitize(more_pushed_control),
    }
    with open(DATA_DIR / "eda_narrative_themes.json", "w", encoding="utf-8") as f:
        json.dump(themes_artifact, f, indent=2, ensure_ascii=False)
    print("  Saved eda_narrative_themes.json (full theme comparison)")

    # Narrative overview: PROSE ONLY + small preview. Full lists live in eda_narrative_themes.json and eda_narrative_phrases.json (indexer writes to narrative/themes_more_io.json etc.) to avoid token overflow.
    overview = {
        "io": summary_io.get("io_narrative", "").strip() or None,
        "control": summary_control.get("control_narrative", "").strip() or None,
        "connections": _build_connections_narrative_with_themes(
            summary_io,
            summary_control,
            more_pushed_io[:100],
            more_pushed_control[:100],
            more_pushed_phrases_io=more_phrases_io[:80],
            more_pushed_phrases_control=more_phrases_control[:80],
        ),
        "narratives_more_pushed_by_io_preview": more_pushed_io[:30],
        "narratives_more_pushed_by_control_preview": more_pushed_control[:30],
        "narrative_phrases_more_pushed_by_io_preview": more_phrases_io[:30],
        "narrative_phrases_more_pushed_by_control_preview": more_phrases_control[:30],
        "note": "Full theme lists in narrative/themes_more_io.json, narrative/themes_more_control.json. Full phrase lists in narrative/phrases_io.json, narrative/phrases_control.json, narrative/phrases_more_io.json, narrative/phrases_more_control.json.",
    }
    with open(DATA_DIR / "eda_narrative_overview.json", "w", encoding="utf-8") as f:
        json.dump(_json_sanitize(overview), f, indent=2, ensure_ascii=False)
    print("  Saved eda_narrative_overview.json (prose + preview only; full lists in theme/phrase artifacts)")

    # Narrative graph: nodes and edges between narratives + EDA terms
    _build_and_draw_narrative_graph(overview, DATA_DIR, FIG_DIR)
    print("  Saved eda_narrative_graph.json, figures/narrative_connections_graph.png")

    # List what was actually written so user can verify
    try:
        pngs = sorted(FIG_DIR.glob("*.png"))
        if pngs:
            print("Done. Figures written to:", FIG_DIR)
            for p in pngs:
                print("  ", p.name)
        else:
            print("WARNING: No .png files in", FIG_DIR)
            print("  Check write permissions and that run_eda_for_group() completed without errors.")
    except Exception as e:
        print("Done. (Could not list figures:", e, ")")


if __name__ == "__main__":
    run()
