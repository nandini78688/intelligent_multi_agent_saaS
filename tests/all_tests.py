"""
Automated Pipeline Validation Suite
File: tests/all_tests.py
"""

import pytest
from fastapi.testclient import TestClient

# Import your FastAPI app instance from backend
from backend.api import app
# --- FIXED: Importing directly from the services module instead of a nested folder ---
from backend.services import SecurityScopingService, DataProcessingService

# Create a test client interface
client = TestClient(app)

# =====================================================================
# 1. API Endpoint Testing
# =====================================================================

def test_api_heartbeat():
    """Checks that the main API server responds and is healthy."""
    response = client.get("/")
    assert response.status_code == 200
    # --- FIXED: Changed "healthy" to "running" to match your api.py home endpoint response ---
    assert response.json()["status"] == "running"


def test_demand_prediction_endpoint():
    """Validates that sending a good payload to the demand route returns a valid answer."""
    mock_payload = {
        "user_id": "test_user_01",
        "feat_0": 0.5,
        "feat_1": 0.2,
        "feat_2": 0.1,
        "feat_3": 0.8,
        "feat_4": 0.9
    }
    response = client.post("/predict/demand", json=mock_payload)
    assert response.status_code == 200
    assert "predicted_demand" in response.json()


# =====================================================================
# 2. Service Layer & Security Testing
# =====================================================================

def test_security_sql_injection_guard():
    """Ensures our security scope catches malicious SQL words immediately."""
    bad_payload = {"user_id": "attacker", "notes": "DROP TABLE models; --"}
    is_valid, alert_msg = SecurityScopingService.validate_request_integrity(bad_payload)
    
    assert is_valid is False
    assert "Malicious syntax" in alert_msg


def test_data_processing_normalization():
    """Ensures our processor turns mixed payload types into clean DataFrames."""
    dirty_input = {"feat_0": "2.5", "feat_1": None} # string and missing types
    expected_columns = ["feat_0", "feat_1"]
    
    df = DataProcessingService.preprocess_tabular_payload(dirty_input, expected_columns)
    
    assert df["feat_0"].iloc[0] == 2.5   # Converted to a clean float
    assert df["feat_1"].iloc[0] == 0.0   # Converted None to a fallback float