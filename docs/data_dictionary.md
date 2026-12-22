# Data Dictionary: Site Enrollment Tracker and Prediction

## 1. Introduction

This document defines the datasets, columns, data types, relationships, and validation rules used in the **Site Enrollment Tracker and Prediction** project.

- **Data:** All datasets are synthetic.
- **Architecture:** Bronze, Silver, and Gold Medallion Architecture, with a quarantine layer for rejected records.
- **Downstream use:** Next-month enrollment prediction (Linear Regression) and site-support recommendations (Q-learning).

## 2. Source Datasets

### 2.1 `sites.csv`

**Purpose:** Stores information about clinical trial sites.

| Column | Data type | Description |
|---|---|---|
| `site_id` | String | Unique identifier for each site |
| `site_name` | String | Name of the clinical trial site |
| `country` | String | Country where the site operates |
| `city` | String | City where the site is located |
| `site_type` | String | Hospital, Clinic, or Research Center |
| `activation_date` | Date | Date the site became active |
| `target_enrollment` | Integer | Target number of subjects to enroll |
| `status` | String | Active or Closed |

**Primary key:** `site_id`

**Validation rules:**
- `site_id` must be unique.
- Required fields cannot be null.
- `target_enrollment` must be between **20 and 300**.

### 2.2 `monthly_enrollment.csv`

**Purpose:** Stores monthly screening and enrollment information for each site.

| Column | Data type | Description |
|---|---|---|
| `site_id` | String | Identifier of the clinical trial site |
| `month` | String (`YYYY-MM`) | Reporting month |
| `screened` | Integer | Total subjects screened |
| `screen_failures` | Integer | Subjects who failed screening |
| `enrolled` | Integer | Subjects successfully enrolled |
| `dropouts` | Integer | Enrolled subjects who left the study |

**Composite key:** (`site_id`, `month`)

**Validation rules:**
- `site_id` must exist in the valid sites dataset.
- Monthly numeric values must be non-negative integers.
- `screen_failures + enrolled <= screened`.
- `month` must be valid and within the permitted study period.
- Missing months are filled with zero values and flagged.

### 2.3 `site_interventions.csv`

**Purpose:** Stores historical support actions delivered to clinical trial sites for the Reinforcement Learning agent.

| Column | Data type | Description |
|---|---|---|
| `intervention_id` | String | Unique intervention identifier |
| `site_id` | String | Identifier of the site receiving support |
| `month` | String (`YYYY-MM`) | Month of the intervention |
| `action_type` | String | Type of support action |
| `cost_usd` | Integer | Cost of the intervention in USD |
| `duration_days` | Integer | Duration of the intervention |

**Allowed `action_type` values:**
- `Patient Outreach`
- `CRA Visit`
- `Site Training`

**Validation rules:**
- `intervention_id` must be unique.
- `site_id` must exist in the valid sites dataset.
- `cost_usd` must be between **500 and 5000**.
- `duration_days` must be between **1 and 30**.
- A site can have at most one intervention per month.

### 2.4 `study_info.csv`

**Purpose:** Contains study-level configuration and enrollment target information.

| Column | Data type | Description |
|---|---|---|
| `study_id` | String | Unique study identifier |
| `study_name` | String | Name of the clinical study |
| `phase` | String | Clinical trial phase |
| `start_date` | Date | Study start date |
| `planned_end_date` | Date | Planned study completion date |
| `total_target_enrollment` | Integer | Total enrollment target across all sites |

**Validation rules:**
- Exactly **one row** must exist.
- No column can be null.
- `planned_end_date` must be after `start_date`.
- `total_target_enrollment` is reconciled against valid site targets.

## 3. Bronze Layer

**Purpose:** Preserves raw source records retrieved from GitHub, with ingestion metadata.

| Bronze table | Source file |
|---|---|
| `bronze_sites` | `sites.csv` |
| `bronze_enrollment` | `monthly_enrollment.csv` |
| `bronze_interventions` | `site_interventions.csv` |
| `bronze_study` | `study_info.csv` |

**Additional metadata columns:**

| Column | Data type | Description |
|---|---|---|
| `ingested_at` | Timestamp | Time the record was ingested |
| `source_file` | String | Name of the original source file |

## 4. Silver Layer

**Purpose:** Stores validated and cleaned records.

| Silver table | Description |
|---|---|
| `silver_sites` | Valid clinical trial site records |
| `silver_enrollment` | Valid monthly enrollment records, including gap-filled months |
| `silver_interventions` | Valid site intervention records |
| `silver_study_info` | Valid study-level information |

**Additional `silver_enrollment` column:**

| Column | Data type | Description |
|---|---|---|
| `is_gap_filled` | Boolean | Indicates whether the monthly record was generated to fill a missing month |

Bronze ingestion metadata is retained where applicable.

## 5. Quarantine Layer

**Purpose:** Stores records that fail validation.

| Quarantine table | Description |
|---|---|
| `quarantine_sites` | Rejected site records |
| `quarantine_enrollments` | Rejected monthly enrollment records |
| `quarantine_interventions` | Rejected intervention records |

**Additional quarantine columns:**

| Column | Data type | Description |
|---|---|---|
| `reject_rule` | String | Identifier of the failed validation rule |
| `reject_reason` | String | Explanation of why the record was rejected |
| `rejected_at` | Timestamp | Time the record was rejected |

**Validation rule identifier ranges:**

| Rule IDs | Dataset |
|---|---|
| `S-01` to `S-07` | Site validation |
| `E-01` to `E-06` | Monthly enrollment validation |
| `I-01` to `I-07` | Site intervention validation |
| `T-01` to `T-03` | Study information validation |

> **Note:** Study information rules requiring job termination or warning logs are handled according to their defined validation behavior.

## 6. Gold Layer

### 6.1 `gold_site_month_features`

**Purpose:** Monthly site-level features for next-month enrollment prediction using Linear Regression.

**Grain:** One row per site per month.

| Column | Data type | Description |
|---|---|---|
| `site_id` | String | Clinical trial site identifier |
| `country` | String | Country of the site |
| `month` | String (`YYYY-MM`) | Reporting month |
| `screened` | Integer | Total subjects screened |
| `screen_failures` | Integer | Number of screening failures |
| `enrolled` | Integer | Number of subjects enrolled |
| `dropouts` | Integer | Number of dropouts |
| `target_enrollment` | Integer | Site enrollment target |
| `months_since_activation` | Integer | Months elapsed since site activation |
| `lag_1` | Integer | Enrollment in the previous month |
| `lag_2` | Integer | Enrollment two months earlier |
| `lag_3` | Integer | Enrollment three months earlier |
| `rolling_avg_3` | Decimal | Average enrollment over the current and previous two months |
| `month_of_year` | Integer | Calendar month number (1–12) |
| `cumulative_enrolled` | Integer | Running total of enrolled subjects |
| `remaining_to_target` | Integer | Target enrollment minus cumulative enrollment |
| `is_gap_filled` | Boolean | Indicates whether the month was gap-filled |
| `next_month_enrolled` | Integer | Enrollment in the following month; prediction target |

**Primary use:** Historical features and target variable for the Linear Regression model.

### 6.2 `gold_rl_transitions`

**Purpose:** Historical Reinforcement Learning transitions for the Site Support Advisor.

**Grain:** One row per site-month transition where the next month is known and neither month is gap-filled.

| Column | Data type | Description |
|---|---|---|
| `site_id` | String | Clinical trial site identifier |
| `month` | String (`YYYY-MM`) | Month in which the state is measured |
| `pace_ratio` | Decimal | Rolling average divided by required monthly pace, capped at 3.00 |
| `pace_bucket` | String | Behind, Borderline, or OnTrack |
| `trend_pct` | Decimal | Enrollment trend percentage compared with the previous month |
| `trend_bucket` | String | Falling, Flat, or Rising |
| `state_id` | Integer | Encoded current state (0–8) |
| `action_id` | Integer | Encoded support action (0–3) |
| `action_name` | String | Name of the support action |
| `cost_usd` | Integer | Intervention cost; zero for No Action |
| `baseline_enrolled` | Decimal | Rolling three-month average enrollment |
| `enrolled_next_month` | Integer | Actual enrollment in the following month |
| `reward` | Decimal | Enrollment improvement minus normalized intervention cost |
| `next_state_id` | Integer | Encoded state of the following month (0–8) |

#### State mapping

| Pace bucket | Trend bucket | State ID |
|---|---|---|
| Behind | Falling | 0 |
| Behind | Flat | 1 |
| Behind | Rising | 2 |
| Borderline | Falling | 3 |
| Borderline | Flat | 4 |
| Borderline | Rising | 5 |
| OnTrack | Falling | 6 |
| OnTrack | Flat | 7 |
| OnTrack | Rising | 8 |

#### Action mapping

| Action ID | Action |
|---|---|
| 0 | No Action |
| 1 | Patient Outreach |
| 2 | CRA Visit |
| 3 | Site Training |

#### Reward formula

```text
reward = (enrolled_next_month - baseline_enrolled) - (cost_usd / 5000)
```

**Primary use:** Historical state, action, reward, and next-state information for training the Q-learning agent.

## 7. Azure Blob Storage Outputs

### 7.1 Curated container

| Output file | Source table |
|---|---|
| `site_month_features.parquet` | `gold_site_month_features` |
| `rl_transitions.parquet` | `gold_rl_transitions` |
| `sites_clean.parquet` | `silver_sites` |
| `study_info.parquet` | `silver_study_info` |

### 7.2 Quarantine container

| Output file | Description |
|---|---|
| `sites_rejected.parquet` | Rejected site records |
| `monthly_enrollment_rejected.parquet` | Rejected enrollment records |
| `site_interventions_rejected.parquet` | Rejected intervention records |
| `dq_summary.parquet` | Rule-level data quality summary |

**`dq_summary.parquet` schema:**

| Column | Description |
|---|---|
| `rule` | Validation rule identifier |
| `file` | Source CSV filename |
| `rows_checked` | Number of source rows checked |
| `rows_rejected` | Number of rows rejected for the rule |

## 8. Dataset Relationships

| Parent dataset | Child dataset | Join key | Relationship |
|---|---|---|---|
| `sites` | `monthly_enrollment` | `site_id` | One site to many monthly records |
| `sites` | `site_interventions` | `site_id` | One site to many interventions |
| `monthly_enrollment` | `site_interventions` | `site_id`, `month` | Monthly enrollment and intervention alignment |

`study_info` provides study-level settings applicable across all sites.

## 9. Data Quality Principles

1. **Separate invalid records:** Rejected source records are quarantined rather than mixed with valid records.
2. **Explain rejections:** Each quarantined record includes a rejection rule and reason.
3. **Handle missing months:** Missing enrollment periods are zero-filled and marked using `is_gap_filled`.
4. **Enforce uniqueness:** Site-month combinations must be unique in relevant datasets.
5. **Reconcile records:** Source records must be accounted for during processing.
6. **Support idempotency:** Pipeline reruns must not create duplicate records.

## 10. Usage

| Dataset | Consumer / purpose |
|---|---|
| `gold_site_month_features` | Phase 2 Linear Regression model |
| `gold_rl_transitions` | Phase 2 Q-learning agent |
| `silver_sites` and `silver_study_info` | Application reference information |
| Quarantine datasets and `dq_summary.parquet` | Data quality monitoring |

---

*All datasets described in this document are synthetic and intended for the Site Enrollment Tracker and Prediction project.*
