# DotNex — China InfoOp Twitter EDA & Chat

EDA pipeline, memory indices (tree layout), and Streamlit frontend for influence operation (IO) vs control Twitter analysis. Includes narrative themes and phrases from tweet text, with a chat agent that queries the memory tree.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set:

- `GEMINI_API_KEY` or `GOOGLE_API_KEY` — for the chat agent

Optional: `DOTNEX_DATA_DIR`, `DOTNEX_FIG_DIR`, `MEMORY_DIR`, `DOTNEX_API_URL` (defaults: `data/`, `figures/`, `memory/`, `http://localhost:8000`).

## Data

Put tweet PKLs in `data/`:

- `china_082019_1_tweets_io.pkl`
- `china_082019_1_tweets_control.pkl` (optional)

Then run EDA to generate summaries, figures, and narrative artifacts:

```bash
python run_eda.py
```

Output: `data/*.json`, `figures/*.png`, and narrative overview/themes/phrases. The API indexer (run on startup or manually) builds `memory/indices/` as a **tree**: `meta/`, `hashtags/`, `domains/`, `power_users/`, `narrative/`, etc.

## Run

**API (backend):**

```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

**Frontend:**

```bash
streamlit run app.py
```

Open the app, use **EDA** for metrics and figures, **Chat** to ask questions (agent uses `cat`/`grep` on the memory tree).

## Project layout

- `run_eda.py` — EDA script (no sampling; full data), narrative graph
- `eda_utils.py` — CJK font, Gini, script labels
- `api/main.py` — FastAPI: `/api/eda`, `/api/eda/figures/*`, `/api/chat`, `/api/chat/context`
- `api/agent_tools.py` — Tools: `ls`, `ld`, `cat`, `grep`, `search` over `memory/indices/` tree
- `api/memory_indexer.py` — Builds tree indices from EDA outputs
- `app.py` — Streamlit UI

Ignored by git: `memory/`, `data/`, `figures/`, `.env`, `.venv/`.
