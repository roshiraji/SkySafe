# SkySafe dashboard image.
# Python 3.14 matches the environment that loads the frozen Isolation Forest
# artifacts with joblib 1.6.0. The Azure Functions app stays on Python 3.12
# and is not part of this image.
FROM python:3.14.6-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HOME=/home/skysafe \
    SKYSAFE_DATA_SOURCE=azure \
    AZURE_STORAGE_ACCOUNT_NAME=stskysafedev \
    AZURE_PROCESSED_CONTAINER=processed-aircraft \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_FILE_WATCHER_TYPE=none \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin skysafe

COPY requirements-dashboard.txt .
RUN pip install --no-cache-dir -r requirements-dashboard.txt \
    && rm -rf /root/.cache/pip

COPY dashboard ./dashboard
COPY src ./src
COPY models/anomaly ./models/anomaly

RUN mkdir -p /app/data/processed /app/data/raw \
    && chown -R skysafe:skysafe /app

USER skysafe

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4).read()"

CMD ["python", "-m", "streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true", "--server.fileWatcherType=none", "--browser.gatherUsageStats=false"]
