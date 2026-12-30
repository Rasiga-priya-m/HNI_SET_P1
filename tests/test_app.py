'''from pathlib import Path
 
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest
 
from src.data_loader import DataUnavailable
from test_features import make_features
from test_rl_agent import make_transitions
 
ROOT = Path(__file__).resolve().parents[1]
PAGES = ["app.py", "pages/1_site_details.py", "pages/2_all_sites.py", "pages/3_action_advisor.py",
         "pages/4_model_performance.py", "pages/5_data_quality.py"]
 
TABLES = {
    "features": make_features(),
    "transitions": make_transitions(),
    "sites": pd.DataFrame({"site_id": ["S001", "S002", "S003"], "site_name": ["Alpha", "Beta", "Gamma"],
                           "country": ["India", "Germany", "India"], "status": ["Active"] * 3,
                           "target_enrollment": [100] * 3}),
    "study": pd.DataFrame({"planned_end_date": ["2026-12-31"]}),
    "dq": pd.DataFrame({"rule": ["S-01", "E-01"], "file": ["sites.csv", "monthly_enrollment.csv"],
                        "rows_checked": [10, 100], "rows_rejected": [1, 2]}),
}
 
 
@pytest.fixture(autouse=True)
def fresh_caches():
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    st.cache_data.clear()
    st.cache_resource.clear()
 
 
@pytest.mark.parametrize("page", PAGES)
def test_page_loads_without_error(monkeypatch, page):
    monkeypatch.setattr("src.data_loader.load_table", lambda name: TABLES[name].copy())
    at = AppTest.from_file(str(ROOT / "app" / page), default_timeout=120).run()
    assert not at.exception
 
 
def test_unreachable_blob_shows_a_friendly_message(monkeypatch):          # TC-09
    def broken(name):
        raise DataUnavailable("Could not load the file.")
    monkeypatch.setattr("src.data_loader.load_table", broken)
    at = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=120).run()
    assert not at.exception and len(at.error) == 1 '''
 