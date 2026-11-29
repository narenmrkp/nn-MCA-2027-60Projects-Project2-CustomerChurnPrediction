# RetainIQ AI | Customer Churn & Retention Intelligence

**Project 02/60 · Corporate MNC IT Portfolio 2027 · Data Science & Machine Learning**

![Python](https://img.shields.io/badge/Python-ML-blue) ![CatBoost](https://img.shields.io/badge/Model-CatBoost-yellow) ![FastAPI](https://img.shields.io/badge/FastAPI-v1.1.0-009688) ![Gradio](https://img.shields.io/badge/UI-Gradio-orange) ![Tests](https://img.shields.io/badge/API_tests-18%2F18_passed-brightgreen) ![Data](https://img.shields.io/badge/Data-Synthetic-blueviolet)

> An end-to-end machine learning prototype that converts customer churn probabilities into explainable risk assessments, prioritized retention campaigns and actionable business intelligence.

**Author:** Narendra Nandyala — Former Jr Works Manager (Group-B Gazetted, Ministry of Defence, Govt of India)

[GitHub Profile](https://github.com/narenmrkp) · [Portfolio](https://nn-profile2026.netlify.app/)

## Contents

[Business problem](#business-problem) · [Architecture](#architecture) · [Data](#data) · [Model evaluation](#model-evaluation) · [Business intelligence](#business-intelligence) · [REST API](#rest-api) · [Testing](#testing) · [Troubleshooting](#troubleshooting) · [Screenshots](#screenshots) · [Repository structure](#repository-structure) · [Getting started](#getting-started) · [Limitations](#limitations)

## Business problem

Subscription businesses need to identify customers likely to leave, prioritize limited retention budgets and understand the factors behind model predictions. RetainIQ AI demonstrates a telecom-style workflow that combines calibrated classification, customer segmentation, financial exposure estimation and constrained campaign selection. It is a portfolio prototype, not a deployed commercial service.

| Capability | Observed result |
|---|---:|
| Synthetic customer records | 50,000 |
| Independent holdout records | 7,500 |
| Predictive features | 13 |
| Selected model | CatBoost |
| Test ROC-AUC / PR-AUC | 0.7847 / 0.6202 |
| Recall at optimized review threshold | 98.53% |
| API tests | 18/18 passed |
| Estimated holdout revenue exposure | INR 40,377,031.73 |

## Architecture

```mermaid
flowchart TD
    A[Synthetic customer dataset] --> B[EDA and feature preparation]
    B --> C[Train validation test partitions]
    C --> D[CatBoost native categories]
    C --> E[LightGBM and XGBoost encoded features]
    D --> F[Validation model comparison]
    E --> F
    F --> G[Selected model and log-odds calibration]
    G --> H[Cost-based review threshold]
    H --> I[Holdout evaluation and risk portfolio]
    G --> J[Shared inference engine]
    J --> K[Gradio dashboard]
    J --> L[FastAPI and Swagger]
    I --> M[Segmentation and campaign optimization]
    M --> K
    M --> L
    G --> N[SHAP explanations]
    N --> K
    I --> O[CSV and model artifacts]
    L --> P[HTTP tests and JSON reports]
```

```mermaid
flowchart LR
    A[API client] --> B[API key verification]
    B --> C[Pydantic validation]
    C --> D[Shared CatBoost inference]
    D --> E[Log-odds transform]
    E --> F[Logistic regression calibrator]
    F --> G[Risk classification and financial estimates]
    G --> H[JSON response]
```

**Stack:** Python, pandas, NumPy, scikit-learn, CatBoost, LightGBM, XGBoost, SHAP, Gradio, FastAPI, Pydantic, Uvicorn, Requests, joblib and Google Colab.

## Data

The dataset contains 50,000 synthetic customer records. Customer ID and churn label are excluded from the 13 model inputs. The holdout contains 7,500 customers; its observed churn rate is 29.95%.

| Feature group | Inputs |
|---|---|
| Customer relationship | tenure, contract, auto_renewal |
| Billing | monthly_charges, payment_method, payment_delays |
| Service | internet_service, plan, usage_hours, service_outages |
| Engagement | support_tickets, satisfaction, competitor_offer |

Native categorical columns: `contract`, `internet_service`, `payment_method`, `plan`. CatBoost receives these directly; the other models use the fitted preprocessing pipeline. Model selection and threshold tuning use validation results rather than the independent holdout.

## Model evaluation

### Validation comparison

| Model | PR-AUC | ROC-AUC | Brier score ↓ | Training seconds |
|---|---:|---:|---:|---:|
| LightGBM | 0.5909 | 0.7663 | 0.1694 | 1.37 |
| CatBoost | 0.6014 | 0.7720 | 0.1675 | 7.10 |
| XGBoost | 0.5955 | 0.7705 | 0.1683 | 0.75 |

CatBoost was selected for its strongest validation PR-AUC, ROC-AUC and lowest Brier score among the three candidates.

### Independent test comparison

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| LightGBM | 0.7549 | 0.6487 | 0.3963 | 0.4920 | 0.7808 | 0.6157 | 0.1647 |
| CatBoost | 0.7564 | 0.6548 | 0.3945 | 0.4924 | 0.7847 | 0.6202 | 0.1634 |
| XGBoost | 0.7563 | 0.6504 | 0.4025 | 0.4972 | 0.7816 | 0.6152 | 0.1646 |

### Business-cost threshold optimization

The review threshold of **0.075** minimizes estimated cost among the evaluated validation thresholds, using INR 2,000 per missed churner and INR 150 per unnecessary contact. The high-risk threshold is 0.70.

| Validation threshold | Estimated cost |
|---|---:|
| 0.50 | INR 1,932,600 |
| 0.075 | INR 491,650 |

Estimated validation cost reduction: **74.56%** under the stated cost assumptions.

| Holdout metric at 0.075 | Value |
|---|---:|
| Recall | 98.53% |
| Precision | 33.22% |
| Accuracy | 40.25% |
| F1 | 0.4969 |
| True positives / false negatives | 2,213 / 33 |
| True negatives / false positives | 806 / 4,448 |
| Estimated cost | INR 733,200 |

The high recall comes at the expense of precision and a large review queue. This is a deliberate cost-sensitive operating point, not a claim of 98.53% accuracy.

### Explainable AI

Global mean absolute SHAP values (raw model output):

| Feature | Importance |
|---|---:|
| contract | 0.5351 |
| satisfaction | 0.4399 |
| tenure | 0.4280 |
| competitor_offer | 0.3187 |
| auto_renewal | 0.3135 |
| support_tickets | 0.2717 |
| payment_delays | 0.2382 |
| monthly_charges | 0.2306 |
| service_outages | 0.1843 |
| usage_hours | 0.1272 |
| internet_service | 0.0721 |
| payment_method | 0.0210 |
| plan | 0.0114 |

SHAP explains model behavior, not causal effects.

## Business intelligence

### Risk segmentation

| Risk band | Probability rule | Holdout customers |
|---|---|---:|
| HIGH | p ≥ 0.70 | 394 |
| MEDIUM | 0.075 ≤ p < 0.70 | 6,267 |
| LOW | p < 0.075 | 839 |

| Customer segment | Customers | Estimated revenue exposure (INR) |
|---|---:|---:|
| High Value / HIGH Risk | 264 | 5,081,316.95 |
| High Value / LOW Risk | 267 | 323,488.53 |
| High Value / MEDIUM Risk | 3,219 | 24,615,284.23 |
| Standard Value / HIGH Risk | 130 | 1,110,739.09 |
| Standard Value / LOW Risk | 572 | 259,839.19 |
| Standard Value / MEDIUM Risk | 3,048 | 8,986,363.74 |

Total estimated exposure: **INR 40,377,031.73 (approximately 4.04 crore)** on the holdout only. Annual revenue exposure is monthly charges × 12 × calibrated churn probability. This is an illustrative exposure proxy, not a realized loss or validated lifetime value.

Observed churn by contract: month-to-month 38.53%, one year 22.17%, two year 15.98%. Observed churn by satisfaction ratings 1–5: 50.89%, 42.17%, 33.06%, 26.69%, 17.68%.

### Campaign optimization

| Simulation metric | Result |
|---|---:|
| Budget | INR 100,000 |
| Contact + offer cost per customer | INR 300 |
| Customers selected | 333 |
| Expected customers retained | 73.44 |
| Expenditure / unused budget | INR 99,900 / 100 |
| Expected contribution protected | INR 1,167,183.29 |
| Expected net benefit | INR 1,067,283.29 |
| Simulated ROI | 1,068.35% |

The optimizer ranks eligible customers by positive expected net contribution and selects within the budget. Assumptions: 30% retention effectiveness, 60% gross margin, 12-month horizon and uniform contact/offer cost. Expected retained customers = sum of churn probability × assumed effectiveness. ROI = expected net benefit / campaign expenditure × 100. These are hypothetical outcomes, not measured company profits.

### What-if sensitivity analysis

| Parameter | Before | After |
|---|---:|---:|
| Monthly charges (INR) | 1,499 | 1,349.10 |
| Support tickets | 5 | 3 |
| Service outages | 4 | 2 |
| Satisfaction | 2 | 3 |
| Churn probability | 98.25% | 92.59% |
| Risk | HIGH | HIGH |

The unrounded probability difference is 5.67 percentage points. This is predictive sensitivity, not proof that an intervention will prevent churn.

## REST API

FastAPI v1.1.0 exposes nine business/system endpoints plus Swagger and OpenAPI documentation.

| Method | Path | Purpose | API key |
|---|---|---|---|
| GET | `/health` | Health and model readiness | No |
| GET | `/model/info` | Features, thresholds and calibration | Yes |
| POST | `/predict` | Single customer risk | Yes |
| POST | `/predict/batch` | Batch risk (1–500 customers) | Yes |
| POST | `/what-if` | Modified customer scenario | Yes |
| POST | `/campaign/optimize` | Budget-constrained targeting | Yes |
| GET | `/segments` | Customer segmentation | Yes |
| GET | `/analytics` | Executive analytics | Yes |
| GET | `/metrics` | Model and SHAP reports | Yes |
| GET | `/docs` | Swagger UI | No |
| GET | `/openapi.json` | OpenAPI schema | No |

Authentication uses `X-API-Key`. Missing or invalid keys return 401; invalid request schemas return 422. Keys are generated at runtime and must not be committed.

### Sample request

```json
{
  "tenure": 8,
  "monthly_charges": 1499,
  "contract": "Month-to-month",
  "internet_service": "Fiber",
  "payment_method": "UPI",
  "support_tickets": 5,
  "payment_delays": 3,
  "satisfaction": 2,
  "usage_hours": 25,
  "service_outages": 4,
  "competitor_offer": 1,
  "auto_renewal": 0,
  "plan": "Premium"
}
```

Save the request as `customer.json` and execute from the running Colab environment:

```bash
curl -X POST http://127.0.0.1:8001/predict \
  -H "X-API-Key: $RETAINIQ_API_KEY" \
  -H "Content-Type: application/json" \
  --data @customer.json
```

Set the shell environment variable privately to the runtime-generated key first. For Swagger, open the Colab proxy link, click **Authorize**, enter the key, select an endpoint, click **Try it out**, then **Execute**.

### Example response (selected fields)

```json
{
  "model": "CatBoost",
  "churn_probability": 0.98254808,
  "churn_percentage": 98.25,
  "risk_level": "HIGH",
  "annual_revenue": 17988,
  "estimated_revenue_at_risk": 17674.07,
  "calibration_method": "Log-Odds Platt Scaling"
}
```

The low-risk batch sample returned 0.76% churn probability. Full request examples are in `Swagger_Test_Samples.json`.

## Testing

**18/18 tests passed (100%)**: 12 functional/documentation tests, two authentication tests and four validation tests.

| Test | Method | Expected / actual HTTP | Response (ms) | Result |
|---|---|---|---:|---|
| Health Check | GET | 200 / 200 | 2.91 | PASS |
| Model Information | GET | 200 / 200 | 6.64 | PASS |
| High Risk Prediction | POST | 200 / 200 | 9.65 | PASS |
| Low Risk Prediction | POST | 200 / 200 | 7.72 | PASS |
| Batch Prediction | POST | 200 / 200 | 12.89 | PASS |
| What-if Analysis | POST | 200 / 200 | 12.85 | PASS |
| Campaign Optimization | POST | 200 / 200 | 30.96 | PASS |
| Customer Segmentation | GET | 200 / 200 | 22.45 | PASS |
| Executive Analytics | GET | 200 / 200 | 20.75 | PASS |
| Model Performance | GET | 200 / 200 | 5.35 | PASS |
| Swagger Documentation | GET | 200 / 200 | 3.24 | PASS |
| OpenAPI Schema | GET | 200 / 200 | 41.47 | PASS |
| Missing API Key | POST | 401 / 401 | 4.00 | PASS |
| Invalid API Key | GET | 401 / 401 | 2.29 | PASS |
| Invalid Customer Input | POST | 422 / 422 | 2.85 | PASS |
| Invalid Campaign Budget | POST | 422 / 422 | 2.94 | PASS |
| Empty Batch Validation | POST | 422 / 422 | 3.52 | PASS |
| Incorrect JSON Schema | POST | 422 / 422 | 6.80 | PASS |

All observed requests completed within 42 ms in this local Colab run. These are individual HTTP measurements, not production latency guarantees or load-test percentiles.

## Troubleshooting

| Issue | Root cause | Resolution |
|---|---|---|
| CatBoost categorical feature exception | Numeric preprocessing removed native categorical inputs | Pass the ordered original feature dataframe to CatBoost |
| API prediction 72.88% vs Gradio 98.25% | Logistic calibrator received raw probability rather than log-odds | Reuse original inference function and log-odds transformation |
| Potential training-serving skew | Separate inference implementations | Shared calibrated inference and fail-fast consistency check |

The calibrated probability is obtained by applying the fitted logistic regression to the log-odds of the raw model probability, rather than the probability itself.

| Consistency report | Value |
|---|---:|
| Reference probability | 0.982548079184594 |
| API probability | 0.98254808 |
| Absolute difference | 8.1541 × 10⁻¹⁰ |
| Shared Gradio inference | True |
| Result | PASS |

This debugging exercise demonstrates training-serving parity, native categorical handling, calibration correctness and regression testing.

## Screenshots

The Gradio interface contains eight functional tabs. Add the corresponding screenshots to the paths below. Placeholders are intentionally commented out until the images are uploaded.

### 1. Customer Churn Prediction

<!-- ![Customer Churn Prediction](screenshots/01-customer-churn-prediction.png) -->

### 2. Executive Business Dashboard

<!-- ![Executive Business Dashboard](screenshots/02-executive-business-dashboard.png) -->

### 3. Customer Segmentation

<!-- ![Customer Segmentation](screenshots/03-customer-segmentation.png) -->

### 4. Retention Campaign & ROI

<!-- ![Retention Campaign & ROI](screenshots/04-retention-campaign-roi.png) -->

### 5. What-if Analysis

<!-- ![What-if Analysis](screenshots/05-what-if-analysis.png) -->

### 6. Model Performance

<!-- ![Model Performance](screenshots/06-model-performance.png) -->

### 7. Explainable AI & Dataset

<!-- ![Explainable AI & Dataset](screenshots/07-explainable-ai-dataset.png) -->

### 8. Reports & Downloads

<!-- ![Reports & Downloads](screenshots/08-reports-downloads.png) -->

### 9. Swagger UI

<!-- ![Swagger UI](screenshots/09-swagger-ui.png) -->

### 10. Automated API Test Report

<!-- ![Automated API Test Report](screenshots/10-automated-api-test-report.png) -->

## Repository structure

Suggested layout for publishing the existing notebook and verified exports. Notebook names and screenshot paths are proposed, not confirmed existing repository files.

```text
RetainIQ-AI/
├── README.md
├── notebooks/
│   └── RetainIQ_Project_02.ipynb
├── artifacts/
│   ├── RetainIQ_Project_02.zip
│   └── RetainIQ_API_Reports.zip
├── screenshots/
│   └── (dashboard and Swagger screenshots)
└── .gitignore
```

### Verified export contents

Both uploaded archives passed ZIP integrity checks. The ML archive contains nine files:

- `Model_Performance.csv`
- `Customer_Dataset_50000.csv`
- `Threshold_Optimization.csv`
- `Optimized_Test_Metrics.csv`
- `Prediction_History.csv`
- `RetainIQ_Model.joblib`
- `Validation_Metrics.csv`
- `Global_SHAP_Importance.csv`
- `Customer_Risk_Report.csv`

The API archive contains eleven files:

- `RetainIQ_API_Test_Report.csv`
- `API_Prediction_Results.csv`
- `Batch_Prediction.json`
- `What_If_Analysis.json`
- `Campaign_Optimization.json`
- `Customer_Segments.json`
- `Executive_Analytics.json`
- `Model_Metrics.json`
- `OpenAPI_Schema.json`
- `Swagger_Test_Samples.json`
- `Model_Consistency_Report.json`

## Getting started

1. Save the completed Colab notebook in `notebooks/` and open it in Google Colab.
2. Run the original Phase 1–2 cells to generate data, train models and launch Gradio.
3. Export the ML project ZIP and run the final corrected Phase 3 FastAPI cell in the same runtime. It reuses the existing inference function and saved artifacts without retraining.
4. Review the consistency check and automated HTTP test report; open the generated Swagger proxy link.
5. Export reports using `google.colab.files.download` and save screenshots after removing secrets.

The notebook is the intended execution entry point. A standalone deployment package and pinned dependency lockfile are not supplied in the verified archives. Load joblib artifacts only from trusted sources.

## Limitations

- Synthetic data does not establish real-world generalization, fairness or commercial effectiveness.
- The low review threshold creates many false positives; contact capacity and customer experience require operational validation.
- Revenue exposure, contribution and ROI depend on simplified financial assumptions; no randomized retention experiment has been conducted.
- What-if predictions and SHAP explanations are not causal evidence.
- Colab hosting is temporary; the API key mechanism is a prototype control, not full enterprise identity management.
- Production deployment, concurrent load tests, drift monitoring, model registry, CI/CD and independent security review remain future work.

## Author

**Narendra Nandyala**  
Former Jr Works Manager (Group-B Gazetted, Ministry of Defence, Govt of India)

Corporate MNC IT Portfolio 2027 — Project 02/60  
[GitHub](https://github.com/narenmrkp) | [Portfolio](https://nn-profile2026.netlify.app/)

---

*RetainIQ AI — an educational, reproducible-workflow portfolio prototype for customer retention intelligence. No commercial performance claims are made.*
