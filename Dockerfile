# ---- CardioRisk API image ----
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    TRUSTED_PROXY_CIDRS=10.0.0.0/8 \
    CLIENT_IP_HEADER=True-Client-IP

WORKDIR /code

# Install dependencies first so Docker can cache this layer between code changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

# Copy only what the API needs at runtime.
COPY app ./app
COPY models/random_forest.joblib models/model_metadata.json ./models/

# Run as a non-root user.
RUN useradd --create-home appuser
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ[\"PORT\"]}/health')"

# Render sets $PORT; locally it defaults to 8000.
# --no-proxy-headers: uvicorn must not take the client address from X-Forwarded-For, whose
# left-most entries the client can write. The app reads the client address itself, only from
# Render's internal proxy (TRUSTED_PROXY_CIDRS) and only from True-Client-IP, which Cloudflare
# overwrites. Elsewhere, set TRUSTED_PROXY_CIDRS to your own proxy network, or "" to trust none.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --no-proxy-headers"]
