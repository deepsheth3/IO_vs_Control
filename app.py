"""
Streamlit frontend: EDA (GET /api/eda) and Chat (POST /api/chat) with session history.
"""
import os
import uuid
import streamlit as st
import httpx

API_BASE = os.environ.get("DOTNEX_API_URL", "http://localhost:8000")


def main():
    st.set_page_config(page_title="DotNex", layout="wide")
    st.title("DotNex — China InfoOp Twitter")
    page = st.sidebar.radio("Page", ["EDA", "Chat"], index=0)
    if page == "EDA":
        render_eda()
    else:
        render_chat()


FIGURE_LABELS = {
    "tweet_volume_io": "Tweet volume (IO)",
    "tweet_volume_control": "Tweet volume (Control)",
    "top_hashtags_count_io": "Top hashtags by count (IO)",
    "top_hashtags_count_control": "Top hashtags by count (Control)",
    "top_hashtags_engagement_io": "Top hashtags by engagement (IO)",
    "top_hashtags_engagement_control": "Top hashtags by engagement (Control)",
    "top_hashtag_pairs_io": "Top hashtag pairs (IO)",
    "top_hashtag_pairs_control": "Top hashtag pairs (Control)",
    "top_domains_io": "Top domains (IO)",
    "top_domains_control": "Top domains (Control)",
    "top_power_users_io": "Top power users (IO)",
    "top_power_users_control": "Top power users (Control)",
    "narrative_connections_graph": "Narrative connections (nodes and edges between IO, Control, Connections)",
}


def _render_group_metrics(summary: dict, series: dict | None, prefix: str, _label: str) -> None:
    c1, c2, c3 = st.columns(3)
    c1.metric("Tweets", summary.get(f"{prefix}tweet_count", 0))
    c2.metric("Unique users", summary.get(f"{prefix}user_count", 0))
    c3.metric("Peak day tweets", summary.get(f"{prefix}peak_day_count") or 0)
    if summary.get(f"{prefix}peak_day"):
        st.caption(f"Peak day: {summary[f'{prefix}peak_day']}")
    if series and series.get("burst_dates"):
        st.caption("Burst dates: " + ", ".join(series["burst_dates"][:10]) + (" ..." if len(series["burst_dates"]) > 10 else ""))
    st.subheader("Top hashtags (by count)")
    ht = summary.get(f"{prefix}top_hashtags") or {}
    if ht:
        st.json(dict(list(ht.items())[:15]))
    else:
        st.info("No hashtag data.")
    st.subheader("Top hashtag pairs (co-occurrence)")
    pairs = summary.get(f"{prefix}top_hashtag_pairs") or []
    if pairs:
        for p in pairs[:15]:
            st.text(f"  {p.get('hashtag1','')} + {p.get('hashtag2','')} → {p.get('count',0)}")
    else:
        st.info("No pairs data.")
    st.subheader("Script breakdown")
    ht_script = summary.get(f"{prefix}hashtag_by_script") or {}
    tweet_script = summary.get(f"{prefix}tweet_by_script") or {}
    st.write("Hashtag — CJK:", ht_script.get("cjk", 0), "| Latin:", ht_script.get("latin", 0))
    st.write("Tweets — CJK:", tweet_script.get("cjk", 0), "| Latin:", tweet_script.get("latin", 0))
    st.subheader("Top domains")
    dom = summary.get(f"{prefix}top_domains") or {}
    if dom:
        st.json(dict(list(dom.items())[:15]))
    else:
        st.info("No domain data.")
    st.subheader("Power users (top 10)")
    pu = summary.get(f"{prefix}power_users") or []
    for u in pu[:10]:
        st.text(f"@{u.get('user_screen_name', '')} — engagement: {u.get('eng', 0):,.0f}")
    st.subheader("Engagement concentration")
    gini_t = summary.get(f"{prefix}engagement_gini_tweet")
    gini_u = summary.get(f"{prefix}engagement_gini_user")
    if gini_t is not None:
        st.write("Gini (tweet):", round(gini_t, 4), "| Gini (user):", round(gini_u or 0, 4))
    eng_per_tweet = summary.get(f"{prefix}engagement_per_tweet_mean")
    eng_per_user = summary.get(f"{prefix}engagement_per_user")
    if eng_per_tweet is not None:
        st.write("Engagement per tweet (mean):", round(eng_per_tweet, 2), "| per user:", round(eng_per_user or 0, 2))
    top10 = summary.get(f"{prefix}top10_engagement_share")
    if top10 is not None:
        st.write("Top-10 user share:", round(top10, 3))


def _render_group_figures(fig_names: list[str]) -> None:
    for name in fig_names:
        try:
            with httpx.Client(timeout=10.0) as client:
                r = client.get(f"{API_BASE}/api/eda/figures/{name}")
            if r.status_code == 200:
                label = FIGURE_LABELS.get(name, name.replace("_", " ").title())
                st.markdown(f"**{label}**")
                st.image(r.content, use_container_width=True)
        except Exception:
            pass


def render_eda():
    st.header("EDA Summary")
    try:
        with httpx.Client(timeout=30.0) as client:
            r = client.get(f"{API_BASE}/api/eda")
            r.raise_for_status()
            data = r.json()
    except Exception as e:
        st.error(f"Could not load EDA: {e}. Start the API: uvicorn api.main:app --reload")
        return

    summary_io = data.get("summary", {})
    series_io = data.get("series")
    summary_control = data.get("control_summary")
    series_control = data.get("control_series")
    narrative_overview = data.get("narrative_overview") or {}

    # All narratives and connections at the top
    if narrative_overview.get("io") or narrative_overview.get("control") or narrative_overview.get("connections"):
        st.subheader("Narrative overview & connections")
        if narrative_overview.get("io"):
            with st.expander("IO (influence operation) narrative", expanded=True):
                st.write(narrative_overview["io"])
        if narrative_overview.get("control"):
            with st.expander("Control narrative", expanded=True):
                st.write(narrative_overview["control"])
        if narrative_overview.get("connections"):
            with st.expander("Connections between IO and control", expanded=True):
                st.markdown(narrative_overview["connections"])
        themes_io = narrative_overview.get("narratives_more_pushed_by_io") or narrative_overview.get("io_narrative_themes") or []
        themes_control = narrative_overview.get("narratives_more_pushed_by_control") or []
        if themes_io or themes_control:
            st.subheader("Narratives from tweet text")
            if narrative_overview.get("narratives_more_pushed_by_io"):
                st.markdown("**Themes more pushed by IO** (relatively more in IO than control):")
                st.caption(", ".join(x.get("term", "").replace("_", " ") for x in themes_io[:25]))
            elif narrative_overview.get("io_narrative_themes"):
                st.markdown("**Top narrative themes in IO tweets**:")
                st.caption(", ".join(x.get("term", "").replace("_", " ") for x in themes_io[:25]))
            if themes_control:
                st.markdown("**Themes more pushed by control**:")
                st.caption(", ".join(x.get("term", "").replace("_", " ") for x in themes_control[:25]))
        # Narrative phrases (3–6 word) for deep study
        phrases_io = narrative_overview.get("narrative_phrases_more_pushed_by_io") or narrative_overview.get("io_narrative_phrases") or []
        phrases_control = narrative_overview.get("narrative_phrases_more_pushed_by_control") or []
        if phrases_io or phrases_control:
            st.subheader("Narrative phrases (multi-word, from tweet text)")
            if narrative_overview.get("narrative_phrases_more_pushed_by_io"):
                with st.expander("Phrases more pushed by IO (relatively more in IO than control)", expanded=True):
                    for x in phrases_io[:40]:
                        st.text(f"  \"{x.get('phrase', '')}\" — IO: {x.get('io_count', 0)}, control: {x.get('control_count', 0)}, ratio: {x.get('ratio', '—')}")
            elif narrative_overview.get("io_narrative_phrases"):
                with st.expander("Top narrative phrases in IO tweets", expanded=True):
                    for x in phrases_io[:40]:
                        st.text(f"  \"{x.get('phrase', '')}\" — {x.get('count', 0)}")
            if phrases_control:
                with st.expander("Phrases more pushed by control", expanded=False):
                    for x in phrases_control[:40]:
                        st.text(f"  \"{x.get('phrase', '')}\" — IO: {x.get('io_count', 0)}, control: {x.get('control_count', 0)}, ratio: {x.get('ratio', '—')}")
        # Narrative graph (nodes and edges)
        try:
            with httpx.Client(timeout=10.0) as client:
                r = client.get(f"{API_BASE}/api/eda/figures/narrative_connections_graph")
            if r.status_code == 200:
                st.markdown("**Narrative connections (nodes and edges)**")
                st.image(r.content, use_container_width=True)
        except Exception:
            pass
        st.divider()

    try:
        with httpx.Client(timeout=10.0) as client:
            list_r = client.get(f"{API_BASE}/api/eda/figures/list")
            all_figures = list_r.json().get("figures", []) if list_r.status_code == 200 else []
    except Exception:
        all_figures = []
    # If API returned no figures, try known names (in case list was empty but files exist)
    if not all_figures and list(FIGURE_LABELS):
        all_figures = list(FIGURE_LABELS.keys())
    fig_io = [n for n in all_figures if n.endswith("_io")]
    fig_control = [n for n in all_figures if n.endswith("_control")]

    tab_io, tab_control = st.tabs(["IO (influence operation)", "Control"])
    with tab_io:
        st.subheader("IO group")
        narrative_io = summary_io.get("io_narrative")
        if narrative_io:
            st.markdown("**Narrative summary**")
            st.write(narrative_io)
            st.divider()
        _render_group_metrics(summary_io, series_io, "io_", "IO")
        st.divider()
        st.subheader("IO graphs")
        _render_group_figures(fig_io)
        if not fig_io:
            st.caption("No figures. Start the API (uvicorn api.main:app --reload), then run: python run_eda.py")

    with tab_control:
        if summary_control is not None:
            st.subheader("Control group")
            narrative_control = summary_control.get("control_narrative")
            if narrative_control:
                st.markdown("**Narrative summary**")
                st.write(narrative_control)
                st.divider()
            _render_group_metrics(summary_control, series_control or {}, "control_", "Control")
            st.divider()
            st.subheader("Control graphs")
            _render_group_figures(fig_control)
            if not fig_control:
                st.caption("No figures. Start the API (uvicorn api.main:app --reload), then run: python run_eda.py")
        else:
            st.info("No control EDA yet. Run python run_eda.py (control PKL must be present).")


def render_chat():
    st.header("Chat (agent with memory tools)")
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = str(uuid.uuid4())
    session_id = st.session_state["session_id"]

    # Show context (IO vs IO + Control) from API
    try:
        with httpx.Client(timeout=5.0) as client:
            ctx_r = client.get(f"{API_BASE}/api/chat/context")
            ctx = ctx_r.json() if ctx_r.status_code == 200 else {}
    except Exception:
        ctx = {}
    context_label = ctx.get("indices", "EDA indices")
    st.caption(f"Session: {session_id[:8]}... | Context: {context_label}")

    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    if prompt := st.chat_input("Ask about the dataset (IO and control)..."):
        st.session_state["messages"].append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.write(prompt)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Thinking..."):
                    with httpx.Client(timeout=60.0) as client:
                        r = client.post(f"{API_BASE}/api/chat", json={"session_id": session_id, "message": prompt})
                        r.raise_for_status()
                        reply = r.json().get("reply", "[No reply]")
            except Exception as e:
                reply = f"[Error: {e}]"
            st.write(reply)
        st.session_state["messages"].append({"role": "assistant", "content": reply})

    if st.sidebar.button("New session"):
        st.session_state["session_id"] = str(uuid.uuid4())
        st.session_state["messages"] = []
        st.rerun()


if __name__ == "__main__":
    main()
