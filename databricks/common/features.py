from pyspark.sql import functions as F
from pyspark.sql.window import Window
from . import config as C
 
_month_index = lambda c: F.substring(c, 1, 4).cast("int") * 12 + F.substring(c, 6, 2).cast("int")
 
 
def build_features(enrollment, valid_sites):
    """Gold site-month features (18 columns). `enrollment` is the gap-filled silver table."""
    sites = valid_sites.select(
        "site_id", "country", F.col("target_enrollment").cast("int").alias("target_enrollment"),
        F.substring(F.col("activation_date").cast("string"), 1, 7).alias("_act_month"))
    w = Window.partitionBy("site_id").orderBy("month")
    w3 = w.rowsBetween(-2, 0)                                  # this month and the 2 before
    wc = w.rowsBetween(Window.unboundedPreceding, 0)           # running total
    return (
        enrollment.join(sites, "site_id")
        .withColumn("months_since_activation", _month_index(F.col("month")) - _month_index(F.col("_act_month")))
        .withColumn("lag_1", F.lag("enrolled", 1).over(w))
        .withColumn("lag_2", F.lag("enrolled", 2).over(w))
        .withColumn("lag_3", F.lag("enrolled", 3).over(w))
        .withColumn("rolling_avg_3", F.avg("enrolled").over(w3).cast("decimal(6,2)"))
        .withColumn("month_of_year", F.substring(F.col("month"), 6, 2).cast("int"))
        .withColumn("cumulative_enrolled", F.sum("enrolled").over(wc).cast("int"))
        .withColumn("remaining_to_target", F.col("target_enrollment") - F.col("cumulative_enrolled"))
        .withColumn("next_month_enrolled", F.lead("enrolled", 1).over(w))
        .select("site_id", "country", "month", "screened", "screen_failures", "enrolled", "dropouts",
                "target_enrollment", "months_since_activation", "lag_1", "lag_2", "lag_3",
                "rolling_avg_3", "month_of_year", "cumulative_enrolled", "remaining_to_target",
                "is_gap_filled", "next_month_enrolled"))
 
 
def build_rl_transitions(features, interventions, end_month, reward_per_subject=C.REWARD_PER_SUBJECT):
    """Gold RL transitions (14 columns): state, action, reward, next state."""
    end_index = int(end_month[:4]) * 12 + int(end_month[5:7])
    months_left = F.greatest(F.lit(1), F.lit(end_index) - _month_index(F.col("month")))
    required_pace = F.col("remaining_to_target") / months_left
    pace = F.when(F.col("remaining_to_target") <= 0, F.lit(C.PACE_CAP)).otherwise(
        F.least(F.lit(C.PACE_CAP), F.col("rolling_avg_3").cast("double") / required_pace))
    trend = (F.col("enrolled") - F.col("lag_1")) / F.when(F.col("lag_1") == 0, 1).otherwise(F.col("lag_1"))
 
    df = (features
          .withColumn("_pace", pace).withColumn("_trend", trend)
          .withColumn("_p", F.when(F.col("_pace") < C.PACE_BEHIND, 0)
                             .when(F.col("_pace") < C.PACE_ON_TRACK, 1).otherwise(2))
          .withColumn("_t", F.when(F.col("_trend") < -C.TREND_BAND, 0)
                             .when(F.col("_trend") <= C.TREND_BAND, 1).otherwise(2))
          .withColumn("state_id", F.when(F.col("lag_1").isNotNull(), F.col("_p") * 3 + F.col("_t"))))
 
    w = Window.partitionBy("site_id").orderBy("month")
    df = (df.withColumn("next_state_id", F.lead("state_id").over(w))
            .withColumn("_next_gap", F.lead("is_gap_filled").over(w))
            .filter(~F.col("is_gap_filled") & (F.col("_next_gap") == False)      # noqa: E712
                    & F.col("state_id").isNotNull() & F.col("next_state_id").isNotNull()
                    & F.col("next_month_enrolled").isNotNull()))
 
    interv = interventions.select("site_id", "month", "action_type", F.col("cost_usd").cast("int").alias("cost_usd"))
    df = df.join(interv, ["site_id", "month"], "left")
    cost = F.coalesce(F.col("cost_usd"), F.lit(0))
    return df.select(
        "site_id", "month",
        F.col("_pace").cast("decimal(4,2)").alias("pace_ratio"),
        F.when(F.col("_p") == 0, "Behind").when(F.col("_p") == 1, "Borderline").otherwise("OnTrack").alias("pace_bucket"),
        F.col("_trend").cast("decimal(6,2)").alias("trend_pct"),
        F.when(F.col("_t") == 0, "Falling").when(F.col("_t") == 1, "Flat").otherwise("Rising").alias("trend_bucket"),
        F.col("state_id").cast("int"),
        F.when(F.col("action_type") == "Patient Outreach", 1).when(F.col("action_type") == "CRA Visit", 2)
         .when(F.col("action_type") == "Site Training", 3).otherwise(0).alias("action_id"),
        F.coalesce(F.col("action_type"), F.lit("No Action")).alias("action_name"),
        cost.alias("cost_usd"),
        F.col("rolling_avg_3").alias("baseline_enrolled"),
        F.col("next_month_enrolled").alias("enrolled_next_month"),
        ((F.col("next_month_enrolled") - F.col("rolling_avg_3")) - cost / reward_per_subject)
            .cast("decimal(8,2)").alias("reward"),
        F.col("next_state_id").cast("int"))