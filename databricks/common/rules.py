from pyspark.sql import functions as F
from pyspark.sql.window import Window
from . import config as C
 
def _failed(cond):
    return ~F.coalesce(cond, F.lit(False))          # null counts as failed
 
def apply_rules(df, rules, helpers=()):
    """rules = [(id, reason, condition)]. Returns (valid, quarantine)."""
    df = (df.withColumn("reject_rule",   F.concat_ws(", ", *[F.when(_failed(c), F.lit(r)) for r, _, c in rules]))
            .withColumn("reject_reason", F.concat_ws("; ", *[F.when(_failed(c), F.lit(m)) for _, m, c in rules])))
    reject = ["reject_rule", "reject_reason"]
    valid = df.filter(F.col("reject_rule") == "").drop(*helpers, *reject)
    quarantine = df.filter(F.col("reject_rule") != "").drop(*helpers).withColumn("rejected_at", F.current_timestamp())
    return valid, quarantine
 
def validate_sites(df):
    df = df.withColumn("_rn", F.row_number().over(
        Window.partitionBy("site_id").orderBy("site_name", "country", "city")))
    act = F.to_date(F.col("activation_date").cast("string"), "yyyy-MM-dd")
    tgt = F.col("target_enrollment").cast("double")
    lo, hi = C.ACTIVATION_RANGE
    rules = [
        ("S-01", "Invalid, null or duplicate site_id", F.col("site_id").rlike("^S[0-9]{3}$") & (F.col("_rn") == 1)),
        ("S-02", "site_name or city is null", F.col("site_name").isNotNull() & F.col("city").isNotNull()),
        ("S-03", "Invalid country", F.col("country").isin(C.COUNTRIES)),
        ("S-04", "Invalid site_type", F.col("site_type").isin(C.SITE_TYPES)),
        ("S-05", "Invalid or out-of-range activation_date", act.between(F.lit(lo).cast("date"), F.lit(hi).cast("date"))),
        ("S-06", "Invalid target_enrollment", tgt.between(*C.TARGET_RANGE) & (tgt == F.floor(tgt))),
        ("S-07", "Invalid status", F.col("status").isin(C.STATUSES)),
    ]
    return apply_rules(df, rules, helpers=["_rn"])
 
def check_study_info(df, valid_sites):
    """T-01 and T-02 raise ValueError. T-03 returns a list of warnings."""
    if df.count() != 1:
        raise ValueError("T-01 FAILED: expected exactly 1 row")
    row = df.first()
    if any(v is None for v in row):
        raise ValueError("T-01 FAILED: null value in Study Info")
    d = df.select(F.to_date(F.col("start_date").cast("string"), "yyyy-MM-dd").alias("s"),
                  F.to_date(F.col("planned_end_date").cast("string"), "yyyy-MM-dd").alias("e")).first()
    if not (d.s and d.e and d.e > d.s):
        raise ValueError("T-02 FAILED: planned_end_date must be after start_date")
    study = float(row["total_target_enrollment"])
    sites = valid_sites.agg(F.sum(F.col("target_enrollment").cast("double"))).first()[0]
    return [] if study == sites else [f"T-03: study target {study} != valid sites target {sites}"]

def validate_enrollment(df, valid_sites, last_month=C.LAST_MONTH):
    ref = valid_sites.select(
        "site_id", F.substring(F.col("activation_date").cast("string"), 1, 7).alias("_act_month"))
    num = lambda c: F.col(c).cast("double")
    df = (df.withColumn("_id", F.monotonically_increasing_id())      # original order, for "keep first"
            .join(ref, "site_id", "left")
            .withColumn("_rn", F.row_number().over(Window.partitionBy("site_id", "month").orderBy("_id"))))
    counts_ok = F.lit(True)
    for c in C.COUNT_COLS:
        counts_ok = counts_ok & (num(c) >= 0) & (num(c) == F.floor(num(c)))
    rules = [
        ("E-01", "site_id not in valid sites", F.col("_act_month").isNotNull()),
        ("E-02", "month not YYYY-MM or not a real month", F.col("month").rlike(r"^\d{4}-(0[1-9]|1[0-2])$")),
        ("E-03", "duplicate (site_id, month)", F.col("_rn") == 1),
        ("E-04", "count is negative or not a whole number", counts_ok),
        ("E-05", "screen_failures + enrolled > screened", num("screen_failures") + num("enrolled") <= num("screened")),
        ("E-06", "month before activation or after last month",
            (F.col("month") >= F.col("_act_month")) & (F.col("month") <= last_month)),
    ]
    return apply_rules(df, rules, helpers=["_id", "_act_month", "_rn"])
 
 
def fill_gaps(valid):
    """E-07: add zero rows for missing months between each site's first and last month."""
    for c in C.COUNT_COLS:
        valid = valid.withColumn(c, F.col(c).cast("int"))
    months = (valid.groupBy("site_id")
              .agg(F.min("month").alias("first"), F.max("month").alias("last"))
              .select("site_id", F.explode(F.sequence(
                  F.to_date(F.concat(F.col("first"), F.lit("-01"))),
                  F.to_date(F.concat(F.col("last"), F.lit("-01"))),
                  F.expr("interval 1 month"))).alias("d"))
              .select("site_id", F.date_format("d", "yyyy-MM").alias("month")))
    return (months.join(valid, ["site_id", "month"], "left")
            .withColumn("is_gap_filled", F.col("screened").isNull())
            .fillna(0, subset=C.COUNT_COLS))


def validate_interventions(df, valid_sites):
    ref = valid_sites.select(
        "site_id", F.substring(F.col("activation_date").cast("string"), 1, 7).alias("_act_month"))
    num = lambda c: F.col(c).cast("double")
    whole = lambda c, lo, hi: num(c).between(lo, hi) & (num(c) == F.floor(num(c)))
    df = (df.withColumn("_id", F.monotonically_increasing_id())
            .join(ref, "site_id", "left")
            .withColumn("_rn_id", F.row_number().over(Window.partitionBy("intervention_id").orderBy("_id")))
            .withColumn("_rn_sm", F.row_number().over(Window.partitionBy("site_id", "month").orderBy("_id"))))
    rules = [
        ("I-01", "Invalid, null or duplicate intervention_id", F.col("intervention_id").rlike(r"^I\d{4}$") & (F.col("_rn_id") == 1)),
        ("I-02", "site_id not in valid sites", F.col("_act_month").isNotNull()),
        ("I-03", "Invalid action_type", F.col("action_type").isin(C.ACTION_TYPES)),
        ("I-04", "cost_usd not a whole number in range", whole("cost_usd", *C.COST_RANGE)),
        ("I-05", "duration_days not a whole number in range", whole("duration_days", *C.DURATION_RANGE)),
        ("I-06", "Invalid month or before site activation month",
            F.col("month").rlike(r"^\d{4}-(0[1-9]|1[0-2])$") & (F.col("month") >= F.col("_act_month"))),
        ("I-07", "duplicate (site_id, month)", F.col("_rn_sm") == 1),
    ]
    valid, quarantine = apply_rules(df, rules, helpers=["_id", "_act_month", "_rn_id", "_rn_sm"])
    valid = (valid.withColumn("cost_usd", F.col("cost_usd").cast("int"))          # valid rows, so the cast is safe
                  .withColumn("duration_days", F.col("duration_days").cast("int")))
    return valid, quarantine