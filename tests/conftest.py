
import sys
from pathlib import Path
 
import pytest
from pyspark.sql import SparkSession
 
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "databricks"))
 
 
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
         .config("spark.sql.shuffle.partitions", "1").config("spark.ui.enabled", "false").getOrCreate())
    yield s
    s.stop()
 