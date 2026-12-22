# Site Enrollment Tracker and Prediction

## 1. Project Overview

**Site Enrollment Tracker and Prediction** is a data engineering and machine learning project designed to help clinical study managers monitor enrollment performance across clinical trial sites.

The solution aims to:

- Track monthly enrollment at each clinical trial site.
- Identify sites that are behind their enrollment targets.
- Predict next-month enrollment.
- Recommend suitable site-support actions using Reinforcement Learning.

> **Data note:** The project uses synthetic clinical trial data.

## 2. Business Objective

Clinical study managers need visibility into site-level enrollment performance to identify potential delays and decide where additional support may be required.

This project develops a data pipeline and prediction solution to support those decisions.

## 3. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Programming and data processing |
| GitHub REST API | Source data ingestion |
| Azure Databricks | Data processing |
| PySpark | Data validation and transformation |
| Delta Lake | Bronze, Silver, and Gold tables |
| Azure Blob Storage | Curated and quarantine data storage |
| Pandas | Data handling and Parquet processing |
| Pytest | Automated testing |
| Scikit-learn | Linear Regression |
| NumPy | Reinforcement Learning |
| Streamlit | Web application (Phase 2) |

## 4. Project Architecture

The project follows the **Medallion Architecture**.

### 4.1 Bronze Layer

- Retrieves four synthetic CSV files from GitHub using the GitHub Contents API.
- Stores raw data as Delta tables.
- Adds ingestion metadata.

### 4.2 Silver Layer

- Applies data validation rules.
- Separates valid records from rejected records.
- Stores rejected records with their rejection rule and reason.
- Fills missing monthly enrollment records where required.

### 4.3 Gold Layer

- Creates `gold_site_month_features` for enrollment prediction.
- Creates `gold_rl_transitions` for Reinforcement Learning.

### 4.4 Azure Blob Storage

Publishes curated and quarantine Parquet datasets for downstream use.

## 5. Source Datasets

The project uses four input CSV files located in the repository's `data/` directory.

| Source file | Description |
|---|---|
| `sites.csv` | Clinical trial site information |
| `monthly_enrollment.csv` | Monthly screening and enrollment data |
| `site_interventions.csv` | Historical site-support interventions |
| `study_info.csv` | Study-level configuration and enrollment targets |

For detailed schemas and validation constraints, see [`docs/data_dictionary.md`](docs/data_dictionary.md).

## 6. Output Tables

### Bronze

- `bronze_sites`
- `bronze_enrollment`
- `bronze_interventions`
- `bronze_study`

### Silver

- `silver_sites`
- `silver_enrollment`
- `silver_interventions`
- `silver_study_info`

### Quarantine

- `quarantine_sites`
- `quarantine_enrollments`
- `quarantine_interventions`

### Gold

- `gold_site_month_features`
- `gold_rl_transitions`

## 7. Azure Blob Outputs

### 7.1 Curated Container

| File | Description |
|---|---|
| `site_month_features.parquet` | Site-month features for enrollment prediction |
| `rl_transitions.parquet` | Historical transitions for Q-learning |
| `sites_clean.parquet` | Validated site reference data |
| `study_info.parquet` | Validated study information |

### 7.2 Quarantine Container

- Rejected records in Parquet format.
- `dq_summary.parquet` containing rule-level data quality metrics.

## 8. Data Quality and Validation

The pipeline implements validation rules for:

- Site information.
- Study information.
- Monthly enrollment.
- Site interventions.

Invalid records are separated into quarantine tables with their rejection rule and reason.

**Reconciliation:** Checks verify that input records are accounted for by valid and rejected records. Gap-filled enrollment records are tracked separately.

## 9. Automated Testing

**Pytest** is used to test:

- Data validation functions.
- Gold feature calculations.
- Relevant business logic.

Run tests from the project root:

```bash
pytest -v
```

## 10. Project Status

### Phase 1: Data Engineering

Scope:

- GitHub API ingestion.
- Bronze Delta ingestion.
- Data profiling.
- Silver validation and quarantine.
- Gold feature engineering.
- Gold RL transition generation.
- Azure Blob publishing.
- Automated unit testing.
- Documentation.

### Phase 2: Machine Learning and Web Application

**Planned development:**

- Linear Regression for next-month enrollment prediction.
- Q-learning-based Site Support Advisor.
- Streamlit dashboard.
- Model evaluation and deployment.

## 11. Security

- GitHub and Azure credentials are stored in Databricks secret scopes.
- Credentials must never be committed to GitHub.
- Synthetic datasets are used for this project.

## 12. Repository Structure

```text
HNI_SET_P1/
├── data/
├── databricks/
├── common/
├── tests/
├── docs/
│   ├── data_dictionary.md
│   ├── design.md
│   └── runbook.md
├── README.md
└── requirements.txt
```

## 13. Maintainer

| Field | Value |
|---|---|
| Project | Site Enrollment Tracker and Prediction |
| Phase | Phase 1: Data Engineering |
| Repository | `HNI_SET_P1` |
