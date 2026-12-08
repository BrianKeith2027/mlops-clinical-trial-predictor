# 🧬 MLOps Clinical Trial Predictor

An MLOps pipeline for predicting clinical trial outcomes (success or failure) from trial
metadata, on synthetic data: an XGBoost training script tracked in MLflow, a FastAPI
service that serves the model and labels its own fallbacks, a Streamlit demo, Docker
Compose for the three services, and a GitHub Actions pipeline that lints, tests, scans,
and builds the container.

> ### 📍 Project status: in active development
>
> **Committed and working:** `src/model/train.py` (XGBoost training with stratified
> 5-fold CV, MLflow logging, synthetic data generation when no dataset is present), `src/api/main.py` (FastAPI with `/predict`, `/health`,
> `/model-info`; SHAP explanations when a model is loaded, clearly labelled heuristic
> fallback when it is not), `src/app/demo.py` (Streamlit), `Dockerfile`,
> `docker-compose.yml`, `.github/workflows/ci.yml`, `tests/test_api.py` (18 tests),
> `conftest.py`.
>
> **Not yet built:** hyperparameter search, data-validation gate, model registry
> helpers, config files, EDA and experiment notebooks, model and data test modules.
> The Roadmap at the end lists each one.
>
> **Known gap, and the first roadmap item:** `train.py` and the API do not yet share a
> feature contract. Training engineers its own features (encoded area, molecule type,
> enrollment per site, complexity score, and so on) and saves an XGBoost `model.json`;
> the API expects a 10-field input and loads a `.joblib` that nothing writes yet. Until
> the shared contract lands, the API serves its labelled heuristic fallback. No trained
> model is committed and this README states no metrics.

## 📋 Overview

Clinical trials are expensive, long, and fail often: most drug candidates that enter
Phase I never reach approval. This project applies machine learning to trial metadata
(phase, therapeutic area, sponsor type, enrollment, trial design, endpoint type, site
count, duration, biomarker use, prior-phase success) to estimate the probability of trial
success, so a portfolio team can prioritize attention toward higher-probability programs.

**Intended end use:** pharmaceutical data science and clinical operations teams scoring
incoming protocols, flagging high-risk studies early, and supporting portfolio-level
decisions through a REST API or a dashboard. Everything here runs on synthetic data
shaped like ClinicalTrials.gov metadata; nothing is trained on or evaluated against real
trial records.

## 🎯 What is in the box

| Component | Status | Notes |
|---|---|---|
| XGBoost classifier with stratified k-fold CV | built | `src/model/train.py`; metrics logged to MLflow, model saved to `models/model.json` |
| MLflow experiment tracking | built | parameters, metrics, and model artifact logged per run |
| FastAPI serving: `/predict`, `/health`, `/model-info` | built | response reports `model_version` and `explanation_method`; fallbacks are labelled, never silent |
| SHAP explanations per prediction | built | `TreeExplainer` when a model is loaded; heuristic top factors otherwise, labelled `heuristic-fallback` |
| Streamlit demo | built | overview, single prediction, analytics, portfolio pages |
| Docker Compose: API + MLflow + Streamlit | built | `docker-compose.yml` |
| CI: lint, tests with coverage, Bandit scan, Docker build with health check | built | `.github/workflows/ci.yml` |
| API test suite | built | `tests/test_api.py`, 18 tests, includes the no-unproduced-metrics guarantee |
| Shared feature contract: train.py artifacts loadable by the API | not built | top roadmap item; API runs on the labelled fallback until then |
| Hyperparameter search (Optuna) | planned | not wired into `train.py` yet |
| Data-validation gate (Great Expectations or Pandera) | planned | Pydantic validates API input today |
| Model registry helpers, config files, notebooks | planned | see Roadmap |

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        MLOps PIPELINE                                   │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐              │
│  │  📥 DATA      │    │  🧠 TRAIN     │    │  📦 REGISTRY  │              │
│  │  Synthetic   │───▶│  XGBoost +   │───▶│  MLflow      │              │
│  │  or CSV      │    │  5-fold CV   │    │  run + model │              │
│  └──────────────┘    └──────────────┘    └──────┬───────┘              │
│                                                  ▼                      │
│                                        ┌──────────────────┐            │
│                                        │  🚀 SERVE         │            │
│                                        │  FastAPI + Docker │            │
│                                        └────────┬─────────┘            │
│                              ┌───────────────────┼───────────────┐     │
│                              ▼                   ▼               ▼     │
│                     ┌──────────────┐   ┌──────────────┐ ┌────────────┐│
│                     │  /predict    │   │  /health     │ │ Streamlit  ││
│                     │  + SHAP      │   │  /model-info │ │ Demo UI    ││
│                     └──────────────┘   └──────────────┘ └────────────┘│
│                                                                         │
│  ┌──────────────────────────────────────────────────────────────────┐  │
│  │  🔄 CI: GitHub Actions                                            │  │
│  │  ruff + mypy → pytest (coverage) → bandit → docker build + health │  │
│  └──────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────┘
```

## 🚀 Quick start

### Prerequisites

- Python 3.10+
- Docker and Docker Compose (for the three-service stack)
- Optional: an MLflow tracking server (`MLFLOW_TRACKING_URI`, defaults to `http://localhost:5000`)

### Local development

```bash
git clone https://github.com/BrianKeith2027/mlops-clinical-trial-predictor.git
cd mlops-clinical-trial-predictor
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Train: generates a synthetic dataset if data/sample/clinical_trials.csv is absent,
# runs stratified 5-fold CV, saves models/model.json, and logs the run to MLflow.
python src/model/train.py

# Serve. The API runs without a model and returns predictions labelled
# model_version="mock-fallback" with explanation_method="heuristic-fallback".
# (It will keep doing so after training until the shared feature contract lands; see status.)
uvicorn src.api.main:app --reload --port 8000

# Demo
streamlit run src/app/demo.py

# Tests
pytest -q
```

### Docker

```bash
docker-compose up --build
# API:        http://localhost:8000   (docs at /docs)
# MLflow:     http://localhost:5000
# Streamlit:  http://localhost:8501
```

## 🔌 API

Example request and the shape of the response. Values are illustrative. The API reads
`model_version`, `auc_roc`, and `training_date` from `models/metrics.json` when that file
exists; today nothing writes it (see the status block), so these fields are `null` or
`mock-fallback`.

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "phase": "Phase III", "therapeutic_area": "Oncology", "sponsor_type": "Industry",
  "enrollment": 450, "trial_design": "Randomized Controlled", "endpoint_type": "Overall Survival",
  "num_sites": 85, "duration_months": 36, "has_biomarker": true, "prior_phase_success": true
}'
```

```json
{
  "trial_id": "pred_...",
  "success_probability": 0.72,
  "risk_level": "Medium",
  "top_risk_factors": [{"feature": "therapeutic_area", "impact": -0.15, "direction": "negative"}],
  "model_version": "<from metrics.json, or mock-fallback>",
  "explanation_method": "shap | heuristic-fallback",
  "timestamp": "..."
}
```

`GET /health` returns `model_loaded` so a consumer can tell a real model from the
fallback. `GET /model-info` returns training metadata and `auc_roc` from
`models/metrics.json` when present, otherwise `null` fields. The service never reports a
metric or an explanation it did not produce; `tests/test_api.py` asserts that.

## 🧠 Model

**Training pipeline** (`src/model/train.py`):

1. Load `data/sample/clinical_trials.csv` if present; otherwise generate a seeded synthetic dataset (2,500 records) with realistic phase, area, sponsor, enrollment, duration, and outcome relationships
2. Encode categoricals, build features, split stratified train/test
3. XGBoost classifier with class-weighted samples; stratified 5-fold cross-validation on AUC-ROC
4. Evaluate on the held-out split: AUC-ROC, accuracy, precision, recall, F1
5. Save `models/model.json` and log parameters, metrics, and the model to MLflow (writing `models/metrics.json` and the `.joblib` the API loads is part of the shared-contract work)

**Performance** is whatever the training run logs to MLflow. It is not stated in this
README because no model is committed and a number without the run that produced it is
not a result.

**Explainability:** when a model is loaded the API computes SHAP values with a
`TreeExplainer` and returns the top contributing features per prediction. When it is not,
the API returns heuristic factors and says so in `explanation_method`.

## 📁 Project structure

```
mlops-clinical-trial-predictor/
├── .github/workflows/ci.yml       # lint, test, security scan, docker build + health check
├── Dockerfile
├── docker-compose.yml             # api + mlflow + streamlit
├── requirements.txt
├── conftest.py
├── src/
│   ├── model/train.py             # training pipeline with MLflow
│   ├── api/main.py                # FastAPI service with labelled fallbacks
│   └── app/demo.py                # Streamlit demo
├── tests/test_api.py              # 18 tests on the API contract
├── data/sample/                   # optional CSV input (not committed)
└── models/                        # model.json created by train.py (not committed)
```

## 🛠️ Tech stack

| Category | Technology |
|---|---|
| ML | XGBoost, scikit-learn |
| Explainability | SHAP |
| API | FastAPI, Uvicorn, Pydantic |
| Experiment tracking | MLflow |
| Containers | Docker, Docker Compose |
| CI | GitHub Actions: ruff, mypy, pytest + coverage, Bandit |
| Dashboard | Streamlit, Plotly |
| Testing | pytest, httpx |
| Language | Python 3.10+ |

## 🔄 CI

`.github/workflows/ci.yml` runs on every push and pull request:

1. **Lint:** `ruff check src/ tests/`; `mypy src/` (advisory, `continue-on-error`)
2. **Test:** `pytest tests/ --cov=src`, coverage uploaded as an artifact
3. **Security:** `bandit -r src/`, report uploaded as an artifact
4. **Docker:** build the image, start the container, `curl /health`, stop

## 📈 End-use scenarios

| Scenario | Who | How |
|---|---|---|
| Trial risk scoring | clinical ops analysts | POST trial parameters to `/predict`, read probability and top factors |
| Portfolio prioritization | R&D leadership | batch-score active trials, rank by predicted success |
| Protocol what-if | biostatisticians | adjust parameters in Streamlit, see the effect |
| Submission strategy | regulatory affairs | use SHAP factors to understand which design choices carry risk |

## 🗺️ Roadmap

**Built:** `src/model/train.py`, `src/api/main.py`, `src/app/demo.py`, `Dockerfile`,
`docker-compose.yml`, `.github/workflows/ci.yml`, `tests/test_api.py`, `conftest.py`

**Planned, in order:**

- [ ] Shared feature contract: one `src/model/features.py` used by both `train.py` and the API; `train.py` writes `models/xgb_trial_predictor.joblib` and `models/metrics.json`; an end-to-end test trains, serves, and asserts `model_loaded: true`
- [ ] `src/model/predict.py` and `src/model/registry.py` (MLflow registry helpers)
- [ ] Hyperparameter search in `train.py` (Optuna), with the search space in `config/model_config.yaml`
- [ ] Data-validation gate before training (Great Expectations or Pandera)
- [ ] `tests/test_model.py` and `tests/test_data.py`
- [ ] `notebooks/01_eda.ipynb`, `notebooks/02_model_experiments.ipynb`
- [ ] Drift monitoring on inputs and outcome distribution
- [ ] ClinicalTrials.gov ETL for a real (de-identified, public) dataset, with the evaluation redone on it

## 👤 Author

**Brian Stratton**
Senior AI Engineer | Data Engineer | Doctoral Researcher, UMD Smith
[LinkedIn](https://www.linkedin.com/in/briankstratton/) | [GitHub](https://github.com/BrianKeith2027)

## 📄 License

MIT. See [LICENSE](LICENSE).
