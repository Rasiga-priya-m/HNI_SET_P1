import sys
from pathlib import Path
 
import pytest
 
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "databricks"), str(ROOT / "app")]
 
 
@pytest.fixture(scope="session")
def spark():
    from pyspark.sql import SparkSession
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
         .config("spark.sql.shuffle.partitions", "1").config("spark.ui.enabled", "false").getOrCreate())
    yield s
    s.stop()