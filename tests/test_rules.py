import sys
from pathlib import Path
 
import pytest
from pyspark.sql import SparkSession
 
# make databricks/common importable
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "databricks"))
 
from common.rules import validate_sites,validate_enrollment, fill_gaps, validate_interventions, check_study_info
 
 
# ---------- Spark session: Databricks Connect, then notebook session, then local ----------
@pytest.fixture(scope="session")
def spark():
    try:
        from databricks.connect import DatabricksSession          # VS Code with Databricks Connect
        yield DatabricksSession.builder.getOrCreate()
        return
    except ImportError:
        pass
    active = SparkSession.getActiveSession()
    if active is not None:                                        # Databricks notebook
        yield active
        return
    s = (SparkSession.builder.master("local[1]").appName("tests")   # CI, where Java exists
         .config("spark.sql.shuffle.partitions", "1")
         .config("spark.ui.enabled", "false").getOrCreate())
    yield s
    s.stop()
 
 
# ---------- Test data ----------
SITES = ("site_id string, site_name string, city string, country string, site_type string, "
         "activation_date string, target_enrollment string, status string")
 
GOOD_SITE = dict(site_id="S001", site_name="Alpha", city="Pune", country="India",
                 site_type="Hospital", activation_date="2026-06-30",
                 target_enrollment="100", status="Active")
 
mk = lambda spark, ddl, *rows: spark.createDataFrame(list(rows), ddl)
rules_of = lambda q: {r for row in q.collect() for r in row["reject_rule"].split(", ")}
 
 
# ---------- Sites (S-01 to S-07) ----------
def test_good_site_passes(spark):
    valid, q = validate_sites(mk(spark, SITES, GOOD_SITE))
    assert (valid.count(), q.count()) == (1, 0)
 
 
@pytest.mark.parametrize("rule, change", [
    ("S-01", dict(site_id="X1")),                       # wrong format
    ("S-02", dict(city=None)),                          # null city
    ("S-03", dict(country="France")),                   # not an allowed country
    ("S-04", dict(site_type="Pharmacy")),               # not an allowed site type
    ("S-05", dict(activation_date="2027-01-01")),       # outside the date range
    ("S-06", dict(target_enrollment="10")),             # below the minimum of 20
    ("S-07", dict(status="Paused")),                    # not Active or Closed
])
def test_site_rule_rejects(spark, rule, change):
    valid, q = validate_sites(mk(spark, SITES, {**GOOD_SITE, **change}))
    assert valid.count() == 0
    assert rule in rules_of(q)
 
 
def test_null_site_id_is_rejected(spark):
    valid, q = validate_sites(mk(spark, SITES, {**GOOD_SITE, "site_id": None}))
    assert valid.count() == 0 and "S-01" in rules_of(q)
 
 
def test_duplicate_site_id_keeps_one(spark):                         # TC-02
    dup = {**GOOD_SITE, "site_name": "Beta"}
    valid, q = validate_sites(mk(spark, SITES, GOOD_SITE, dup))
    assert (valid.count(), q.count()) == (1, 1)
    assert valid.first()["site_name"] == "Alpha"                     # first by site_name is kept
    assert rules_of(q) == {"S-01"}
 
 
def test_all_failed_rules_are_recorded(spark):
    bad = {**GOOD_SITE, "country": "France", "status": "Paused"}
    _, q = validate_sites(mk(spark, SITES, bad))
    assert rules_of(q) == {"S-03", "S-07"}
 
 
def test_valid_plus_rejected_equals_input(spark):                    # reconciliation
    rows = [GOOD_SITE,
            {**GOOD_SITE, "site_id": "S002", "country": "France"},
            {**GOOD_SITE, "site_name": "Beta"}]                      # duplicate of S001
    valid, q = validate_sites(mk(spark, SITES, *rows))
    assert valid.count() + q.count() == len(rows)


 # ---------- Enrollment (E-01 to E-07) ----------
ENR = "site_id string, month string, screened string, screen_failures string, enrolled string, dropouts string"
GOOD_ENR = dict(site_id="S001", month="2026-07", screened="10", screen_failures="2", enrolled="5", dropouts="1")
 
 
@pytest.fixture
def valid_sites(spark):                         # S001 activated in 2026-07
    return mk(spark, SITES, GOOD_SITE)
 
 
def test_good_enrollment_passes(spark, valid_sites):
    valid, q = validate_enrollment(mk(spark, ENR, GOOD_ENR), valid_sites)
    assert (valid.count(), q.count()) == (1, 0)
 
 
@pytest.mark.parametrize("rule, change", [
    ("E-01", dict(site_id="S999")),             # site not in valid sites
    ("E-02", dict(month="2026-13")),            # not a real month
    ("E-04", dict(dropouts="2.5")),             # not a whole number
    ("E-05", dict(screened="3")),               # 2 failures + 5 enrolled > 3 screened (TC-03)
    ("E-06", dict(month="2026-05")),            # before the activation month
    ("E-06", dict(month="2026-11")),            # after the last month
])
def test_enrollment_rule_rejects(spark, valid_sites, rule, change):
    valid, q = validate_enrollment(mk(spark, ENR, {**GOOD_ENR, **change}), valid_sites)
    assert valid.count() == 0
    assert rule in rules_of(q)
 
 
def test_activation_month_itself_is_allowed(spark, valid_sites):
    valid, _ = validate_enrollment(mk(spark, ENR, {**GOOD_ENR, "month": "2026-07"}), valid_sites)
    assert valid.count() == 1
 
 
def test_duplicate_site_month_keeps_first(spark, valid_sites):       # E-03
    second = {**GOOD_ENR, "enrolled": "4"}
    valid, q = validate_enrollment(mk(spark, ENR, GOOD_ENR, second), valid_sites)
    assert valid.first()["enrolled"] == "5"
    assert rules_of(q) == {"E-03"}
 
 
def test_enrollment_valid_plus_rejected_equals_input(spark, valid_sites):
    rows = [GOOD_ENR, {**GOOD_ENR, "site_id": "S999"}, {**GOOD_ENR, "enrolled": "4"}]
    valid, q = validate_enrollment(mk(spark, ENR, *rows), valid_sites)
    assert valid.count() + q.count() == len(rows)
 
 
def test_fill_gaps_adds_zero_row(spark, valid_sites):                # E-07
    rows = [{**GOOD_ENR, "month": "2026-06"}, {**GOOD_ENR, "month": "2026-08"}]
    valid, _ = validate_enrollment(mk(spark, ENR, *rows), valid_sites)
    out = {r["month"]: r for r in fill_gaps(valid).collect()}
    assert sorted(out) == ["2026-06", "2026-07", "2026-08"]
    assert out["2026-07"]["is_gap_filled"] is True
    assert out["2026-07"]["enrolled"] == 0 and out["2026-07"]["screened"] == 0
    assert out["2026-06"]["is_gap_filled"] is False

 
# ---------- Interventions (I-01 to I-07) ----------
INTV = "intervention_id string, site_id string, month string, action_type string, cost_usd string, duration_days string"
GOOD_INT = dict(intervention_id="I0001", site_id="S001", month="2026-07",
                action_type="Patient Outreach", cost_usd="1500", duration_days="10")
 
 
def test_good_intervention_passes(spark, valid_sites):
    valid, q = validate_interventions(mk(spark, INTV, GOOD_INT), valid_sites)
    assert (valid.count(), q.count()) == (1, 0)
 
 
@pytest.mark.parametrize("rule, change", [
    ("I-01", dict(intervention_id="X1")),               # wrong format
    ("I-02", dict(site_id="S999")),                     # site not in valid sites
    ("I-03", dict(action_type="Phone Call")),           # not an allowed action
    ("I-04", dict(cost_usd="100")),                     # below 500
    ("I-05", dict(duration_days="31")),                 # above 30
    ("I-06", dict(month="2026-05")),                    # before the activation month
    ("I-06", dict(month="2026-13")),                    # not a real month
])
def test_intervention_rule_rejects(spark, valid_sites, rule, change):
    valid, q = validate_interventions(mk(spark, INTV, {**GOOD_INT, **change}), valid_sites)
    assert valid.count() == 0
    assert rule in rules_of(q)
 
 
def test_intervention_in_activation_month_is_allowed(spark, valid_sites):
    valid, _ = validate_interventions(mk(spark, INTV, {**GOOD_INT, "month": "2026-07"}), valid_sites)
    assert valid.count() == 1
 
 
def test_duplicate_intervention_id_keeps_first(spark, valid_sites):             # I-01
    second = {**GOOD_INT, "month": "2026-08"}
    valid, q = validate_interventions(mk(spark, INTV, GOOD_INT, second), valid_sites)
    assert valid.count() == 1 and rules_of(q) == {"I-01"}
 
 
def test_one_intervention_per_site_month(spark, valid_sites):                   # I-07
    second = {**GOOD_INT, "intervention_id": "I0002"}
    valid, q = validate_interventions(mk(spark, INTV, GOOD_INT, second), valid_sites)
    assert valid.first()["intervention_id"] == "I0001"
    assert rules_of(q) == {"I-07"}
 
 
def test_valid_interventions_have_integer_columns(spark, valid_sites):
    valid, _ = validate_interventions(mk(spark, INTV, GOOD_INT), valid_sites)
    row = valid.first()
    assert row["cost_usd"] == 1500 and row["duration_days"] == 10
 
 
def test_intervention_valid_plus_rejected_equals_input(spark, valid_sites):
    rows = [GOOD_INT, {**GOOD_INT, "intervention_id": "X1", "month": "2026-08"},
            {**GOOD_INT, "intervention_id": "I0002"}]
    valid, q = validate_interventions(mk(spark, INTV, *rows), valid_sites)
    assert valid.count() + q.count() == len(rows)
 
 
# ---------- Study Info (T-01 to T-03) ----------
STUDY = "study_name string, start_date string, planned_end_date string, total_target_enrollment string"
GOOD_STUDY = dict(study_name="X", start_date="2025-01-01", planned_end_date="2026-10-31",
                  total_target_enrollment="100")                                # matches the 100 target of S001
 
 
def test_study_ok_and_matching_target(spark, valid_sites):
    assert check_study_info(mk(spark, STUDY, GOOD_STUDY), valid_sites) == []
 
 
def test_t01_two_rows_stops_job(spark, valid_sites):
    with pytest.raises(ValueError, match="T-01"):
        check_study_info(mk(spark, STUDY, GOOD_STUDY, GOOD_STUDY), valid_sites)
 
 
def test_t01_null_stops_job(spark, valid_sites):
    with pytest.raises(ValueError, match="T-01"):
        check_study_info(mk(spark, STUDY, {**GOOD_STUDY, "study_name": None}), valid_sites)
 
 
def test_t02_end_before_start_stops_job(spark, valid_sites):
    with pytest.raises(ValueError, match="T-02"):
        check_study_info(mk(spark, STUDY, {**GOOD_STUDY, "planned_end_date": "2024-01-01"}), valid_sites)
 
 
def test_t02_same_day_stops_job(spark, valid_sites):
    with pytest.raises(ValueError, match="T-02"):
        check_study_info(mk(spark, STUDY, {**GOOD_STUDY, "planned_end_date": "2025-01-01"}), valid_sites)
 
 
def test_t03_mismatch_warns_without_stopping(spark, valid_sites):
    warnings = check_study_info(mk(spark, STUDY, {**GOOD_STUDY, "total_target_enrollment": "999"}), valid_sites)
    assert len(warnings) == 1 and "T-03" in warnings[0]
 