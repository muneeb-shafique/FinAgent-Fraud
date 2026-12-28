# FinAgent-Fraud web dashboard

The dashboard is served by the FastAPI app, so it uses same-origin API requests.

```bash
pip install -r requirements.txt
pip install -e .
uvicorn finagent.app.api:app --app-dir src --reload
```

Open `http://127.0.0.1:8000`. The interactive API reference is at
`http://127.0.0.1:8000/docs`.

## Analyst workflow

Review the flagged cases, select one to see its transaction details and screening
clues, then choose **Prepare evidence summary** to gather supporting account
activity and published guidance. Review the source-linked draft before recording a
disposition. A screening signal is not a probability of fraud, and the assistant
does not make the final decision or submit a report. PaySim amounts are dataset
units, not verified PKR values. Technical evidence references remain available in
the expandable support details.

The evidence summary uses the configured Gemini or Groq model when a provider key
is present. If the Gemini integration error appears, activate the same Python
environment used to run the dashboard, install dependencies with
`python -m pip install -r requirements.txt`, then restart Uvicorn. Confirm that
`.env` contains a valid provider key and model name. Do not share or commit `.env`.

The detector must have its trained model and configured data available. Investigation
also needs the RAG index and rules setup. Missing dependencies or artifacts are returned
as visible API errors; the dashboard does not substitute mock transactions or reports.

Main routes:

- `GET /api/health`
- `GET /api/cases?limit=100`
- `GET /api/cases/{txn_id}`
- `POST /api/cases/{txn_id}/investigate`
- `GET /api/cases/{txn_id}/report.md` and `/report.json`
- `PUT /api/cases/{txn_id}/review`

Analyst dispositions are stored in `outputs/cache/analyst_reviews.json`. Investigation
reports continue to use the agent's existing report cache.
