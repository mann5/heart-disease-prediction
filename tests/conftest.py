import os

# Disable rate limiting for the test session (tests send hundreds of requests);
# test_rate_limit_returns_429 swaps in a strict limiter explicitly.
os.environ["RATE_LIMIT_PER_MINUTE"] = "0"

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.model import ROOT
from app.schemas import EXAMPLE_PATIENT


@pytest.fixture(scope="session")
def client():
    # Using the client as a context manager runs the startup code that loads the model.
    with TestClient(app) as c:
        yield c


@pytest.fixture
def patient():
    return dict(EXAMPLE_PATIENT)


@pytest.fixture(scope="session")
def heart_df():
    return pd.read_csv(ROOT / "data" / "heart.csv")
