<div align="center">

<h1>FinAgent-Fraud</h1>

<h3>Explainable Fraud Detection with a Regulation-Aware Investigation Agent for the Pakistani Banking Context</h3>

<p>
<img src="https://img.shields.io/badge/Python-3.10%2B-blue" alt="Python">
<img src="https://img.shields.io/badge/Model-XGBoost-orange" alt="XGBoost">
<img src="https://img.shields.io/badge/Explainability-SHAP-green" alt="SHAP">
<img src="https://img.shields.io/badge/Retrieval-RAG-purple" alt="RAG">
<img src="https://img.shields.io/badge/Dashboard-FastAPI--web%20%2B%20Streamlit-red" alt="Dashboard">
<img src="https://img.shields.io/badge/Status-Active%20Development-yellow" alt="Status">
</p>

<p>
<a href="#overview">Overview</a> |
<a href="#key-contributions">Key Contributions</a> |
<a href="#system-architecture">Architecture</a> |
<a href="#methodology">Methodology</a> |
<a href="#results">Results</a> |
<a href="#getting-started">Getting Started</a> |
<a href="#contributors">Contributors</a>
</p>

</div>

<hr>

<h2 id="overview">Overview</h2>

<p>
FinAgent-Fraud is an end-to-end pipeline that screens financial transactions, explains detector flags, and drafts a Suspicious Transaction Report (STR)-style document for a human analyst to review. The project is inspired by published work on LLM-assisted fraud detection and is built to avoid an LLM making the final decision without new evidence.
</p>

<p>
In our design, the detector scores and flags cases; the agent never decides fraud. It gathers evidence such as SHAP values, account history, graph context, configured rules, and retrieved Pakistani AML/CFT text, then writes a cited draft. A validator checks citations against the evidence collected for that report. A human analyst makes the final call.
</p>

<h2 id="key-contributions">Key Contributions</h2>

<table>
<thead>
<tr>
<th>No.</th>
<th>Contribution</th>
<th>Why it matters</th>
</tr>
</thead>
<tbody>
<tr>
<td>1</td>
<td>Exclusion of leakage and account identifier fields</td>
<td>Balance fields, the simulator flag, and account names are excluded from model features to avoid target leakage and identity memorization.</td>
</tr>
<tr>
<td>2</td>
<td>Time-based train and test split</td>
<td>Random splits leak future patterns into training. Training on early steps and testing on later steps mimics deployment.</td>
</tr>
<tr>
<td>3</td>
<td>Account graph context for investigations</td>
<td>Account history and counterparties add evidence after the detector flags a case; graph fields are not currently model features.</td>
</tr>
<tr>
<td>4</td>
<td>Pakistan rules engine</td>
<td>PKR thresholds and red-flag rules grounded in SBP and FMU guidance.</td>
</tr>
<tr>
<td>5</td>
<td>Evidence-only investigation agent with RAG</td>
<td>The agent receives information the classifier does not have, so it adds value instead of repeating the model.</td>
</tr>
<tr>
<td>6</td>
<td>Automatic report validator</td>
<td>Every claim must trace to a SHAP value or a retrieved document, which reduces hallucinated justifications.</td>
</tr>
<tr>
<td>7</td>
<td>Configurable screening threshold</td>
<td>Training selects the highest-recall validation threshold meeting the 0.80 precision floor; <code>FLAG_THRESHOLD</code> remains an optional manual override. No monetary cost ratio is assumed.</td>
</tr>
<tr>
<td>8</td>
<td>Three-way report comparison</td>
<td>The three report modes can be evaluated with the local citation validator; measured results are not fabricated or prefilled.</td>
</tr>
</tbody>
</table>

<h2 id="system-architecture">System Architecture</h2>

<pre>
PaySim transactions
        |
        v
Cleaning and leakage-safe feature engineering
        |
        v
XGBoost classifier
        |
        v
Fraud score and SHAP explanation
        |
        +---- score below threshold ----> no review needed
        |
        +---- score above threshold
                      |
                      v
          Investigation Agent (LLM)
          |            |             |
      Tool 1:       Tool 2:       Tool 3:
      Account       Graph         RAG over SBP/FMU
      history       lookup        documents and rules file
          |            |             |
          +------------+-------------+
                      |
                      v
        STR-style draft report with citations
                      |
                      v
        Validator: claims vs SHAP values and retrieved text
                      |
                      v
        Analyst dashboard: human decides
</pre>

<h2 id="methodology">Methodology</h2>

<h3>1. Data Preparation</h3>

<p>
The package pipeline uses a deterministic, evenly spaced sample of up to 500,000 PaySim rows. The balance columns that leak the label are dropped by its feature builder. The data is synthetic and its amounts are not in PKR.
</p>

<h3>2. Temporal Split</h3>

<p>
Let <i>T</i> be a cut-off time step. The training set contains all transactions with step <i>t</i> &le; <i>T</i>, and the test set contains all transactions with step <i>t</i> &gt; <i>T</i>.
</p>

<h3>3. Investigation Graph Context</h3>

<p>
Account history, node degree, and distinct senders are gathered as investigation evidence after a case is flagged. They are not currently inputs to the XGBoost model. For a receiving account <i>v</i>, the number of distinct senders is
</p>

<p align="center">
<i>d</i><sub>in</sub>(<i>v</i>) = | { <i>u</i> : (<i>u</i>, <i>v</i>) &isin; <i>E</i> } |
</p>

<h3>4. Evaluation Metrics</h3>

<p>
Fraud is rare, so accuracy is misleading. The package reports PR-AUC, recall, precision, F1, MCC, and ROC-AUC. It selects the operating threshold on a validation period by maximizing recall subject to a default 0.80 precision floor, then reports metrics on a later untouched time holdout. Set <code>MIN_VALIDATION_PRECISION</code> to change the target or set <code>FLAG_THRESHOLD</code> to bypass selection.
</p>

<p align="center">
Precision = <i>TP</i> / (<i>TP</i> + <i>FP</i>) &nbsp;&nbsp;&nbsp; Recall = <i>TP</i> / (<i>TP</i> + <i>FN</i>)
</p>

<p align="center">
PR-AUC = &int;<sub>0</sub><sup>1</sup> <i>P</i>(<i>r</i>) d<i>r</i>
</p>

<h3>5. Operating Threshold</h3>

<p>
Validated false-negative and false-positive cost ratios are not available, so the project uses a precision-constrained validation threshold instead of inventing monetary costs. For threshold <i>t</i>, the selector maximizes validation recall subject to precision being at least the configured floor.
</p>

<p align="center">
<i>t</i>* = argmax<sub>t: Precision<sub>val</sub>(t) &ge; 0.80</sub> Recall<sub>val</sub>(t)
</p>

<p>An explicit <code>FLAG_THRESHOLD</code> overrides validation selection; it must be disclosed with reported test metrics.</p>

<h3>6. Report Validation</h3>

<p>
For a generated report with <i>N</i> factual claims, of which <i>V</i> are traceable to a SHAP value or a retrieved document, the citation accuracy is
</p>

<p align="center">
Citation accuracy = <i>V</i> / <i>N</i>
</p>

<h2 id="tech-stack">Tech Stack</h2>

<table>
<thead>
<tr>
<th>Component</th>
<th>Tools</th>
</tr>
</thead>
<tbody>
<tr>
<td>Detection</td>
<td>pandas, scikit-learn, XGBoost, and an MLP comparison baseline</td>
</tr>
<tr>
<td>Explainability</td>
<td>SHAP</td>
</tr>
<tr>
<td>Investigation graph context</td>
<td>Account-history and counterparties tools; not model features</td>
</tr>
<tr>
<td>Retrieval</td>
<td>Configured Sentence Transformers model, FAISS dense index when available, BM25 fallback</td>
</tr>
<tr>
<td>LLM</td>
<td>Groq (Llama 3.3 70B) or Gemini, with response caching</td>
</tr>
<tr>
<td>Dashboard</td>
<td>FastAPI-served static analyst dashboard; Streamlit prototype also available</td>
</tr>
</tbody>
</table>

<h2 id="data-and-knowledge-sources">Data and Knowledge Sources</h2>

<table>
<thead>
<tr>
<th>Source</th>
<th>Purpose</th>
</tr>
</thead>
<tbody>
<tr>
<td><a href="https://www.kaggle.com/datasets/ealaxi/paysim1">PaySim1 on Kaggle</a></td>
<td>Synthetic mobile-money transactions for training and testing the detector</td>
</tr>
<tr>
<td><a href="https://www.sbp.org.pk/bprd/2021/CL1-Annex-B.pdf">SBP AML/CFT/CPF Regulations (2021)</a></td>
<td>Main regulatory rule book for retrieval</td>
</tr>
<tr>
<td><a href="https://www.sbp.org.pk/bprd/2012/C2-AML-CFT-Regulations.pdf">SBP AML/CFT Regulations (2012) with suspicious transaction examples</a></td>
<td>Source of red-flag examples, cited as examples only</td>
</tr>
<tr>
<td><a href="https://www.fmu.gov.pk/wp-content/uploads/2020/05/Guidelines-on-filing-of-Suspicious-Transaction-Reports-for-the-Reporting-Entities.pdf">FMU guidelines on filing STRs</a></td>
<td>Format and content of the draft report</td>
</tr>
<tr>
<td><a href="https://www.fmu.gov.pk/docs/2021/Guidelines-filing-Currency-Transaction-Reports.pdf">FMU guidelines on CTRs</a></td>
<td>Cash transaction reporting threshold</td>
</tr>
<tr>
<td><a href="https://www.fmu.gov.pk/docs/2025/01-FMU-STR-Automation-Project-Schema-Guidelines-Version-2-FInal.pdf">FMU goAML STR schema guidelines (2025)</a></td>
<td>Field structure that the draft report mimics</td>
</tr>
<tr>
<td>Team-written rules file (YAML)</td>
<td>PKR thresholds and red-flag rules mapped to regulatory references</td>
</tr>
</tbody>
</table>

<p>CTR rules compare <code>amount * PKR_SCALE_FACTOR</code> with the configured PKR threshold. The default factor of 1.0 is only a demonstration assumption for synthetic PaySim amounts, not a validated currency conversion; configure and document a defensible value before interpreting these rule hits in PKR.</p>

<p>
The regulation documents are treated as a snapshot. The retrieval corpus date is recorded in the evaluation report because regulators update these documents.
</p>

<h2 id="results">Results</h2>

<h3>Historical XGBoost outputs in <code>notebooks/detector.ipynb</code></h3>

<p>
These are notebook outputs, not valid leakage-safe performance estimates. The notebook creates <code>drain_ratio</code> from <code>oldbalanceOrg</code>, and the tuned threshold below was selected using the test labels. Do not interpret either row as expected deployment performance.
</p>

<table>
<thead>
<tr>
<th>Notebook setting</th>
<th>Precision</th>
<th>Recall</th>
<th>F1</th>
<th>MCC</th>
<th>PR-AUC</th>
<th>ROC-AUC</th>
</tr>
</thead>
<tbody>
<tr>
<td>XGBoost, threshold 0.5</td>
<td>0.9631</td>
<td>0.8880</td>
<td>0.9240</td>
<td>0.9242</td>
<td>0.9851</td>
<td>0.9999</td>
</tr>
<tr>
<td>XGBoost, test-tuned threshold 0.105432</td>
<td>0.8001</td>
<td>0.9962</td>
<td>0.8874</td>
<td>0.8919</td>
<td>0.9851</td>
<td>0.9999</td>
</tr>
</tbody>
</table>

<p>
The existing package model was loaded without retraining. Its feature bundle contains only <code>amount</code>, <code>log_amount</code>, <code>step</code>, and transaction-type indicators. The reported holdout below was independently scored with the package's deterministic 500,000-row sample and time split (test steps 346–426), at <code>FLAG_THRESHOLD=0.5</code>.
</p>

<table>
<thead><tr><th>Model</th><th>Threshold</th><th>PR-AUC</th><th>Recall</th><th>Precision</th><th>F1</th><th>MCC</th><th>ROC-AUC</th></tr></thead>
<tbody>
<tr><td>Existing XGBoost bundle</td><td>0.5</td><td>0.2556</td><td>0.2651</td><td>0.3607</td><td>0.3056</td><td>0.3087</td><td>0.9332</td></tr>
</tbody>
</table>

<h3>Report comparison</h3>

<table>
<thead>
<tr>
<th>Report type</th>
<th>Citation accuracy</th>
<th>Validator pass rate</th>
<th>Time per report</th>
</tr>
</thead>
<tbody>
<tr>
<td>Agent with RAG</td>
<td>TBD</td>
<td>TBD</td>
<td>TBD</td>
</tr>
<tr>
<td>SHAP-only template</td>
<td>TBD</td>
<td>TBD</td>
<td>TBD</td>
</tr>
<tr>
<td>Agent without RAG</td>
<td>TBD</td>
<td>TBD</td>
<td>TBD</td>
</tr>
</tbody>
</table>

<p><code>finagent.evaluation.compare.run_comparison(n_cases)</code> produces per-case citation accuracy, validator pass status, finding count, and elapsed time for Agent + RAG, a SHAP-only template, and Agent without RAG. The comparison has not yet been run on 50 cases; these metrics are not prefilled with simulated values.</p>

<h3>RAG retrieval evaluation (7 labeled queries)</h3>

<table>
<thead><tr><th>Method</th><th>Recall@1</th><th>Recall@4</th><th>MRR</th></tr></thead>
<tbody>
<tr><td>Dense</td><td>0.5714</td><td>0.8571</td><td>0.6952</td></tr>
<tr><td>BM25</td><td>0.7143</td><td>0.8571</td><td>0.7823</td></tr>
<tr><td>Hybrid</td><td>0.5714</td><td>1.0000</td><td>0.7381</td></tr>
</tbody>
</table>

<p>These retrieval metrics are recorded in <code>outputs/reports/rag_retrieval_eval.csv</code>. They measure retrieval against a small labeled query set, not regulatory correctness or analyst quality.</p>

<h2 id="getting-started">Getting Started</h2>

<h3>Prerequisites</h3>

<ul>
<li>Python 3.10 or higher</li>
<li>A free API key for Groq or Gemini</li>
<li>Roughly 8 GB of RAM for the sampled dataset</li>
</ul>

<h3>Installation</h3>

<pre>
git clone https://github.com/AbrarAli256/FinAgent-Fraud/
cd FinAgent-Fraud
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
</pre>

<h3>Configuration</h3>

<pre>
cp .env.example .env
</pre>

<p>
Open <code>.env</code> and add a Groq or Gemini API key to enable LLM drafting. Without a key, the agent uses its deterministic offline evidence-summary path.
</p>

<h3>Run</h3>

<pre>
python -m finagent.detector.train
python -m finagent.detector.mlp
python -m finagent.rag.ingest
uvicorn finagent.app.api:app --app-dir src --reload
</pre>

<p>Open <code>http://127.0.0.1:8000</code> for the API-backed dashboard and <code>http://127.0.0.1:8000/docs</code> for the API reference. The Streamlit prototype can be run with <code>streamlit run src/finagent/app/streamlit_app.py</code>.</p>

<h3>Submit a transaction for review</h3>

<p>
In the dashboard, choose <b>Simulate TX</b> to submit a transaction to the trained detector. The detector uses the configured flag threshold; flagged submissions are added to the review queue and automatically receive an evidence summary. Submitted transactions are held in application memory and are cleared when the API process restarts. PaySim amounts are synthetic dataset units, not PKR.
</p>

<p>
To have the configured LLM provider write the report, set a valid provider key and model in your local <code>.env</code>. If no provider key is configured, the application clearly labels and shows its deterministic offline evidence summary instead; it does not claim that an LLM generated it.
</p>

<h2 id="project-structure">Project Structure</h2>

<pre>
FinAgent-Fraud/
|-- data/
|   |-- raw/
|   |-- processed/
|   |-- rag_docs/
|   |-- rules/
|       |-- pakistan_aml_rules.yaml
|-- frontend/
|-- src/
|   |-- finagent/
|       |-- detector/
|       |-- rag/
|       |-- rules/
|       |-- agent/
|       |-- validator/
|       |-- app/
|       |-- evaluation/
|-- requirements.txt
|-- README.md
</pre>

<h2 id="limitations">Limitations</h2>

<ul>
<li>PaySim is synthetic and its amounts are not in PKR, so the detector demonstrates the method and not production performance.</li>
<li>The notebook metrics are leakage-contaminated: <code>drain_ratio</code> uses <code>oldbalanceOrg</code>, and the tuned threshold was selected on the test set.</li>
<li>Only one transaction dataset is used.</li>
<li>The published package metrics are a read-only evaluation of the existing XGBoost bundle at threshold 0.5; the new validation-selected training pipeline has not been run. The 50-case report comparison and a real compliance analyst study have not been completed.</li>
<li>Graph context is investigation evidence, not a model feature. The MLP baseline is implemented but has no published results. The threshold policy uses a precision constraint, not a validated monetary cost model.</li>
<li>Free LLM tiers have rate limits, and a real bank would host a model inside its own infrastructure to protect customer data.</li>
</ul>

<h2 id="faq">Design Decisions</h2>

<details>
<summary>Why does the agent not make the final decision?</summary>
<p>
The reference study found that an LLM acting as the decider performed worse than the classifier and justified wrong answers convincingly. In our system the agent only gathers evidence and drafts a report. This also matches the principle that a person at the bank is responsible for filing an STR.
</p>
</details>

<details>
<summary>Why remove the balance columns?</summary>
<p>
On PaySim the origin balance columns almost directly reveal fraud. Keeping them produces near-perfect scores that would not hold on real data.
</p>
</details>

<details>
<summary>How would a bank use this?</summary>
<p>
In a future bank deployment, a streaming detector could route only flagged cases to the agent to control cost and latency. This prototype scores the configured PaySim sample; an analyst must review and edit any draft before filing it through official goAML systems.
</p>
</details>

<h2 id="contributors">Contributors</h2>

<table>
<thead>
<tr>
<th>Name</th>
<th>Role</th>
<th>Focus Area</th>
</tr>
</thead>
<tbody>
<tr>
<td>Muneeb</td>
<td>Leader</td>
<td>Detection pipeline, SHAP, threshold selection</td>
</tr>
<tr>
<td>Abrar</td>
<td>Member</td>
<td>Document processing, RAG, Pakistan rules file</td>
</tr>
<tr>
<td>Moeen</td>
<td>Member</td>
<td>Agent, tools, report validator</td>
</tr>
<tr>
<td>Dayyan</td>
<td>Member</td>
<td>Dashboard, evaluation, visualisations</td>
</tr>
</tbody>
</table>

<h2 id="disclaimer">Disclaimer</h2>

<p>
This project is an academic prototype built on synthetic data. It is not a certified compliance product and must not be used to file real regulatory reports without review by qualified personnel.
</p>

<h2 id="license">License</h2>

<p>
Distributed under the MIT License; see <code>LICENSE</code>.
</p>

<hr>

<div align="center">
<p>Built by the FinAgent-Fraud team.</p>
</div>
