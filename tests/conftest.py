import os

# Disable both rate limits for the test session (tests send hundreds of requests);
# the rate-limit tests swap in strict limiters explicitly.
os.environ["RATE_LIMIT_PER_MINUTE"] = "0"
os.environ["RATE_LIMIT_GLOBAL_PER_MINUTE"] = "0"
os.environ.pop("TRUSTED_PROXY_CIDRS", None)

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
