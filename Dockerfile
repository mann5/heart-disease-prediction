# ---- CardioRisk API image ----
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    TRUSTED_PROXY_CIDRS="" \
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
# left-most entries the client can write. The app keys the rate limit on the direct connection.
# No proxy is trusted by default: Render does not document its proxy addresses or a client-IP
# header, so behind Render visitors share the proxy's bucket (stricter, never bypassable).
# Set TRUSTED_PROXY_CIDRS only after confirming the proxy's addresses and header with Render;
# see PROJECT_DOCUMENTATION.md, "Client identification".
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --no-proxy-headers"]
