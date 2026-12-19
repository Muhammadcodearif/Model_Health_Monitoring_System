# Model Health Monitoring System

**GenAI-powered machine learning data drift and model monitoring platform**

An end-to-end MLOps prototype that detects changes in production data, measures model performance degradation, creates monitoring incidents, and uses retrieval-augmented generation (RAG) to generate evidence-grounded root-cause hypotheses and remediation recommendations.

The project demonstrates the monitoring lifecycle using the UCI Default of Credit Card Clients dataset, with **Random Forest** and **XGBoost** as the only candidate classifiers.

## Key features

- Data preprocessing, schema validation and consistent feature engineering
- Stratified reference/production split with controlled data drift simulation
- Random Forest and XGBoost hyperparameter optimization and model comparison
- Statistical drift detection using PSI, Jensen–Shannon divergence and applicable Chi-square tests
- Monitoring of accuracy, precision, recall, F1 score, ROC-AUC, prediction drift and error rates
- Rule-based alert and incident severity classification: NORMAL, WARNING and CRITICAL
- MLflow experiment tracking, model parameters, metrics and artifacts
- PostgreSQL persistence for monitoring runs, drift results, performance metrics, alerts, incidents and AI reports
- Historical incident retrieval using Sentence Transformers and ChromaDB
- Structured GenAI analysis using Gemini 2.5 Flash, including evidence, hypotheses, risk assessment and recommendations
- FastAPI monitoring endpoints and a Streamlit dashboard with Plotly visualizations
- Human review before applying any remediation or retraining recommendation

## System architecture

```mermaid
flowchart TD
    A[Raw credit-default dataset] --> B[Preprocessing and schema validation]
    B --> C[Reference data]
    B --> D[Original production holdout]
    D --> E[Controlled drifted holdout]
    C --> F[Feature pipeline and model training]
    F --> G[Random Forest and XGBoost selection]
    G --> H[MLflow and saved model]
    C --> I[Statistical drift detection]
    D --> I
    E --> I
    H --> J[Model performance and prediction monitoring]
    D --> J
    E --> J
    I --> K[Anomaly and severity engine]
    J --> K
    K --> L[(PostgreSQL)]
    L --> M[Incident retrieval and context builder]
    M <--> N[(ChromaDB vector store)]
    M --> O[Gemini 2.5 Flash]
    O --> P[Structured response validation]
    P --> L
    L --> Q[FastAPI]
    Q --> R[Streamlit dashboard]
    R --> S[Human review]
```

## Technology stack

| Layer | Technologies |
|---|---|
| Programming and data processing | Python, pandas, NumPy, SciPy |
| Machine learning | scikit-learn, Random Forest, XGBoost |
| Experiment tracking | MLflow |
| Statistical monitoring | PSI, Jensen–Shannon divergence, Chi-square |
| Database | PostgreSQL |
| Embeddings and retrieval | Sentence Transformers, all-MiniLM-L6-v2, ChromaDB |
| Generative AI | Google Gemini 2.5 Flash, Google Gen AI SDK, Pydantic |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit, Plotly |
| Development | Git, Python virtual environment |

## Dataset and experiment design

Dataset: [UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/defaultofcreditcardclients)

Target variable: `default_payment_next_month` — 0 (non-default), 1 (default).

| Dataset | Records |
|---|---:|
| Total dataset | 30,000 |
| Reference dataset | 24,000 |
| Training split | 19,200 |
| Validation split | 4,800 |
| Original production holdout | 6,000 |
| Drifted production holdout | 6,000 |

The drifted holdout is a modified copy of the original 6,000-record holdout, not an additional independent dataset. Target labels are preserved. The reference dataset uses a stratified split with random state 42.

The model uses **23 original predictors and 9 engineered features (32 features in total)**. Engineered features summarize repayment delays, bill amounts, payment amounts, credit utilization and recent changes.

### Controlled drift simulation

| Feature | Simulated change |
|---|---|
| Age | +5 years |
| Credit limit | ×1.25 |
| First bill amount | ×1.20 |
| First payment amount | ×1.30 |

These transformations are for controlled experiments only; they do not establish real-world causal relationships or concept drift.

## Model training and results

The two models were optimized using 20 candidate parameter configurations and five-fold stratified cross-validation per classifier (100 search fits for each model).

| Metric | Random Forest | XGBoost |
|---|---:|---:|
| Validation accuracy | 81.13% | **81.94%** |
| Precision | 59.33% | **68.22%** |
| Recall | **46.70%** | 34.37% |
| F1 score | **0.5227** | 0.4571 |
| Validation ROC-AUC | **0.7854** | 0.7814 |
| Cross-validation ROC-AUC | 0.7863 | **0.7884** |
| Average precision | **0.5631** | 0.5550 |
| Selected threshold | 0.65 | 0.52 |

**Selected model: XGBoost**, based on its higher cross-validation ROC-AUC.

- Majority-class baseline: 77.88%
- Earlier reported accuracy: 79.00%
- Selected model accuracy: 81.94%
- Improvement over earlier reported accuracy: **2.94 percentage points**
- Highest observed validation accuracy: 82.02% (XGBoost at threshold 0.50)

Random Forest achieved higher minority-class recall and F1. Because the dataset is imbalanced, accuracy alone is not a sufficient measure of model quality.

### Confusion matrices

| Model | True negative | False positive | False negative | True positive |
|---|---:|---:|---:|---:|
| Random Forest | 3,398 | 340 | 566 | 496 |
| XGBoost | 3,568 | 170 | 697 | 365 |

The validation set includes 3,738 non-default and 1,062 default observations.

## Data drift and model monitoring

The monitoring engine compares reference data with original and drifted production data to identify distribution changes and performance degradation.

- **Population Stability Index (PSI):** compares binned reference and production proportions.
- **Jensen–Shannon divergence (JSD):** quantifies distribution dissimilarity.
- **Chi-square test:** assesses distribution differences in suitable categorical variables.
- **Model monitoring:** evaluates labeled batches and examines prediction scores and predicted class frequencies.

The project uses configurable severity thresholds, rather than treating any single statistic as proof of causation.

| Indicator | Normal | Warning | Critical |
|---|---|---|---|
| PSI | < 0.10 | 0.10 to < 0.25 | ≥ 0.25 |
| JSD | < 0.05 | 0.05 to < 0.10 | ≥ 0.10 |
| Absolute metric degradation | < 0.02 | 0.02 to < 0.05 | ≥ 0.05 |

### Example observed monitoring incident

The supplied successful monitoring and GenAI execution log reported:

| Measurement | Result |
|---|---|
| Incident condition | DRIFT_WITH_DEGRADATION |
| Incident severity | CRITICAL |
| Age PSI | 1.4734 |
| Utilization PSI | 0.2606 |
| Original holdout recall | 0.3496 |
| Drifted holdout recall | 0.3293 |
| Recall decrease | 2.03 percentage points |
| Original predicted default rate | 11.38% |
| Drifted predicted default rate | 10.53% |
| GenAI risk level | HIGH |
| Retraining assessment | INVESTIGATE |

These results are from an intentionally drifted experimental dataset, not a live deployment.

## GenAI root-cause analysis (RAG)

1. Read the current incident and associated monitoring metrics from PostgreSQL.
2. Convert eligible historical incidents into searchable embeddings using all-MiniLM-L6-v2 (384 dimensions).
3. Synchronize incident vectors into ChromaDB and retrieve relevant prior incidents, excluding the current incident.
4. Build the prompt using the current monitoring evidence and available historical context.
5. Generate a structured analysis using Gemini 2.5 Flash.
6. Validate the output schema, historical references and monitoring consistency; retry transient errors within a bounded limit.
7. Save the validated AI report in PostgreSQL and export JSON reports.
8. Present hypotheses and recommendations for human review.

The analysis includes incident summary, root-cause hypotheses, supporting evidence, risk assessment, historical analysis, remediation recommendations, retraining assessment and limitations. When no eligible history is available, the response must not invent historical cases.

The demonstrated run handled a temporary Gemini 503 error, passed historical reference and monitoring consistency checks, and saved an AI report successfully. Its recorded execution time was 9.13 seconds; this is one observed run, not a guaranteed latency.

## Project structure

This is a logical view of the current phased implementation. The exact filenames of database, monitoring and API modules may vary with your local revision.

```text
GenAI-ML-Data-Drift-Model-Monitoring/
├── data/
│   ├── raw/
│   ├── cleaned.csv
│   ├── reference.csv
│   └── production.csv
├── scripts/
│   ├── preprocess_data.py
│   ├── generate_data.py
│   ├── train_model.py
│   └── drift_detection.py
├── models/
│   ├── credit_risk_model.pkl
│   ├── model_metadata.json
│   └── model_comparison.csv
├── genai/
│   ├── genai_analysis.py
│   └── llm_service.py
├── dashboard/
│   ├── app.py
│   ├── api_client.py
│   ├── components.py
│   ├── config.py
│   └── views.py
├── reports/
│   ├── genai_analysis.json
│   ├── genai_summary.json
│   └── ai_recommendations.json
└── README.md
```

The system also contains monitoring, persistence, retrieval and API modules; those paths should be checked against the repository before publishing this tree.

## Installation and local execution

### Prerequisites

- Python and pip
- PostgreSQL running locally
- Gemini API key for GenAI incident analysis
- Internet access for downloading dependencies, embedding models and making Gemini requests
- The UCI Excel dataset placed at `data/raw/default of credit card clients.xls`

### 1. Create a virtual environment

Windows PowerShell, from the project root:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If the project contains a requirements file:

```powershell
python -m pip install -r requirements.txt
```

Otherwise, install the main dependencies (and any additional packages required by your local modules):

```powershell
python -m pip install pandas numpy scipy xlrd scikit-learn xgboost joblib mlflow fastapi uvicorn psycopg2-binary chromadb sentence-transformers google-genai pydantic python-dotenv streamlit plotly requests
```

### 2. Configure services

- Create the PostgreSQL database and run the project's database initialization or schema script.
- Configure the database connection settings using the environment variables supported by the project.
- Set the Gemini API key using the environment variable read by the GenAI configuration.
- Do not commit `.env`, API keys, database credentials or private data to GitHub.
- Keep the local MLflow, FastAPI and Streamlit services bound to localhost during development.

### 3. Prepare reference and production data

Run from the project root (adjust directory paths if your preprocessing scripts are stored elsewhere):

```powershell
python scripts/preprocess_data.py
python scripts/generate_data.py
```

### 4. Train and track the models

```powershell
python scripts/train_model.py
```

Expected artifacts:

```text
models/credit_risk_model.pkl
models/model_metadata.json
models/model_comparison.csv
```

Open MLflow using the tracking configuration defined in your training script.

### 5. Run monitoring and persist incidents

Execute the project's drift detection, model performance, prediction drift, anomaly/alert and database persistence stages in that order. Confirm the configured inputs and script names in your local repository.

The drift detection phase is typically launched as:

```powershell
python scripts/drift_detection.py
```

Confirm that monitoring records and at least one incident have been persisted before running the GenAI stage.

### 6. Generate the GenAI incident analysis

```powershell
python -m genai.genai_analysis
```

Expected reports:

```text
reports/genai_analysis.json
reports/genai_summary.json
reports/ai_recommendations.json
```

### 7. Start the monitoring API

Start Uvicorn with the actual FastAPI application module in your repository. Replace `YOUR_API_MODULE` with the Python import path that defines the FastAPI `app` object.

```powershell
python -m uvicorn YOUR_API_MODULE:app --host 127.0.0.1 --port 8000
```

API documentation: [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

Representative monitoring resources (verify the exact route prefixes in the API documentation):

| Method | Resource |
|---|---|
| GET | /health |
| GET | /drift |
| GET | /model-performance |
| GET | /prediction-drift |
| GET | /alerts |
| GET | /incidents |
| GET | /ai-insights |

### 8. Start the Streamlit dashboard

In a second terminal, activate the same virtual environment, then run:

```powershell
python -m streamlit run dashboard/app.py
```

Dashboard: [http://127.0.0.1:8501](http://127.0.0.1:8501)

If the dashboard raises `ModuleNotFoundError: No module named 'plotly'`, install Plotly in the active virtual environment and relaunch:

```powershell
python -m pip install plotly
python -m streamlit run dashboard/app.py
```

## Dashboard overview

The dashboard is designed to present:

- Model health and key performance indicators
- Feature-level drift results and distribution comparisons
- Model performance and prediction drift
- Severity-based alerts and incident history
- GenAI incident analysis, supporting evidence and recommendations
- Historical monitoring results and report downloads

## Testing and project status

| Component | Evidence / status |
|---|---|
| Model training and selection | Successful training log and model artifacts reported |
| Controlled drift and model monitoring | Critical incident reported |
| PostgreSQL and ChromaDB synchronization | Successful synchronization of one stored incident |
| Gemini RAG analysis and validation | Successful generation, retry handling and persistence |
| Streamlit and FastAPI integration | Dashboard source available; complete end-to-end verification not established by the supplied logs |

No claim of deployment, complete test coverage or automatic remediation is made. The training and monitoring results are recorded benchmark measurements.

## Limitations and future scope

- The project uses a historical public dataset and artificially shifted data.
- Statistical drift does not establish concept drift or causality.
- The selected model has limited recall for the minority class.
- Historical retrieval quality requires a larger, validated incident knowledge base.
- GenAI hypotheses must be reviewed against source evidence before action.
- Future enhancements include scheduled monitoring, regression and integration tests, secure authentication, expanded model support, and gated retraining with explicit human approval.

This is an **academic monitoring and advisory prototype**, not a system for making real-world credit decisions.

## Project authors

**Team G17** — Department of Computer Science, Engineering & Applications, Indira Gandhi Institute of Technology (IGIT), Sarang.

- Subhasmita Nayak
- Saswat Subhadarsi Pattnaik
- Mohammad Aadil Ahmad
- Md Arif Hussain

Project guide: **Mrs. Sibani Samal**

## References

- [UCI Default of Credit Card Clients dataset](https://archive.ics.uci.edu/dataset/350/defaultofcreditcardclients)
- [Random Forests — Breiman (2001)](https://doi.org/10.1023/A:1010933404324)
- [XGBoost — Chen and Guestrin (2016)](https://doi.org/10.1145/2939672.2939785)
- [A Survey on Concept Drift Adaptation — Gama et al. (2014)](https://doi.org/10.1145/2523813)
- [Accelerating the Machine Learning Lifecycle with MLflow](https://people.eecs.berkeley.edu/~matei/papers/2018/ieee_mlflow.pdf)
- [Retrieval-Augmented Generation — Lewis et al. (2020)](https://proceedings.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html)
- [Sentence-BERT — Reimers and Gurevych (2019)](https://aclanthology.org/D19-1410/)
