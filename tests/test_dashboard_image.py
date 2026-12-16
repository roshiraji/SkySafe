"""The dashboard image definition stays free of secrets and deployment files."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_dashboard_image_uses_python_314_and_does_not_embed_secrets() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    runtime = (ROOT / "requirements-dashboard.txt").read_text(encoding="utf-8")

    assert "python:3.14.6-slim-bookworm" in dockerfile
    assert "EXPOSE 8501" in dockerfile
    assert "0.0.0.0" in dockerfile
    assert "headless=true" in dockerfile
    assert "USER skysafe" in dockerfile
    assert "/_stcore/health" in dockerfile
    assert "SKYSAFE_DATA_SOURCE=azure" in dockerfile
    assert "models/anomaly" in dockerfile
    assert "azure_functions" not in dockerfile
    lowered = dockerfile.lower()
    for secret in ("accountkey=", "defaultendpointsprotocol=", "client_secret", "azure_client_secret"):
        assert secret not in lowered

    for excluded in (".venv", ".env", "data/raw", "data/processed", "azure_functions", ".git"):
        assert excluded in ignore
    assert "models/anomaly" not in ignore

    pins = {
        line.split("==", 1)[0].strip().lower()
        for line in runtime.splitlines()
        if "==" in line and not line.lstrip().startswith("#")
    }
    assert {"joblib", "numpy", "scikit-learn"} <= pins
    assert "joblib==1.6.0" in runtime
    assert "numpy==2.5.4" in runtime
    assert "scikit-learn==1.8.0" in runtime
    assert "pytest" not in pins
    assert "matplotlib" not in pins
