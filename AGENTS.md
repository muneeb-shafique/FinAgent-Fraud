# AGENTS.md — instructions for Codex (read this first)

## Project
FinAgent-Fraud: a fraud detector (XGBoost + small MLP, SHAP) plus an LLM investigation
agent that, for FLAGGED transactions only, gathers evidence (account history, graph,
RAG over Pakistani AML documents + our rules file) and writes an STR-style draft report.
Dataset: PaySim (synthetic). Pakistan context comes from SBP/FMU/FATF documents and PKR rules.
Student project, 4 members, 15 days. Keep everything simple and working over fancy.

## Golden rules (never break)
1. The agent NEVER decides fraud. The detector scores; a human analyst decides.
2. Leakage: never use `oldbalanceOrg`, `newbalanceOrig`, `isFlaggedFraud`, or account names as
   model features. They are listed in config/config.yaml -> detector.drop_columns.
3. Split by time (`step`), never randomly. Seed = 42.
4. Report PR-AUC, Recall, Precision, F1, MCC, ROC-AUC. Never report accuracy alone.
5. Every claim in an agent report must cite a tool result (shap / history / graph / rule / document).
   Do not invent regulation names, section numbers, or thresholds. If unknown, write TODO.
6. Never commit `.env`, API keys, data files, PDFs, or model files (see .gitignore).
7. Do not change `src/finagent/schemas.py` without the whole team agreeing (it is the shared contract).

## Who owns what (edit ONLY your own area; ask before touching others)
| Member | Role | Owns |
|---|---|---|
| Muneeb | Detector | src/finagent/detector/**, models/, notebooks/01_*, tests/test_detector*.py |
| Abrar | RAG + Rules | src/finagent/rag/**, src/finagent/rules/**, data/rules/**, tests/test_rag*.py |
| Moeen | Agent + Validator | src/finagent/agent/**, src/finagent/validator/**, tests/test_agent*.py |
| Dayyan | App, Evaluation, Docs, repo admin | src/finagent/app/**, src/finagent/evaluation/**, docs/**, README.md, config/**, mocks.py |

When the user starts a task, ask or infer which member they are, and refuse to edit files
outside that member's area unless the user explicitly says so.

## Tech and commands
- Python 3.10+, package in `src/finagent` (src layout). Install: `pip install -r requirements.txt && pip install -e .`
- Tests: `pytest`
- Dashboard: `streamlit run src/finagent/app/streamlit_app.py`
- Train detector: `python -m finagent.detector.train`
- Build RAG index: `python -m finagent.rag.ingest`
- Config: `config/config.yaml`; secrets: `.env` (copy from `.env.example`).

## Coding style
- Type hints, short docstrings, small functions. No notebooks-only logic: move code into src/.
- Public functions must match docs/INTERFACES.md exactly (names, arguments, return types).
- Until a real module exists, use `finagent.mocks` so others are not blocked.
- Add at least one small pytest per public function.
- Use `pathlib`, read paths from config, no hardcoded absolute paths.
- Keep LLM calls cached (outputs/cache) to save free-tier quota.

## Git workflow
- Branch per member: `feat/detector`, `feat/rag`, `feat/agent`, `feat/app-eval`.
- Small commits, message format: `detector: add time split`. Open a PR into `main`; another member reviews.
- Pull `main` every morning. Never force-push `main`.
