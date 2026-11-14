"""SkySafe timer function: OpenSky ingestion to Azure Blob Storage.

The Function App directory is deployed by itself, so this file adds the
SkySafe ``src`` tree to ``sys.path`` before importing the existing client.

- Local ``func start`` uses ``../src`` from the git repository.
- Azure deployment uses ``vendor/src``, created by ``stage_package.ps1``
  before publish. That copy is the same ``opensky_client.py``.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_APP_DIR = Path(__file__).resolve().parent


def _ensure_src_on_path() -> None:
    candidates = (
        _APP_DIR / "vendor" / "src",
        _APP_DIR.parent / "src",
    )
    for candidate in candidates:
        if (candidate / "ingestion" / "opensky_client.py").is_file():
            location = str(candidate)
            if location not in sys.path:
                sys.path.insert(0, location)
            app_dir = str(_APP_DIR)
            if app_dir not in sys.path:
                sys.path.insert(0, app_dir)
            return
    raise ImportError(
        "SkySafe ingestion code was not found. Local runs use ../src. "
        "Before publishing, run .\\stage_package.ps1 in azure_functions "
        "so vendor/src is included in the package."
    )


_ensure_src_on_path()

import azure.functions as func  # noqa: E402

from ingest_job import run_scheduled_ingestion  # noqa: E402

logger = logging.getLogger("skysafe.ingestion")
app = func.FunctionApp()


@app.timer_trigger(
    schedule="%OPENSKY_SCHEDULE%",
    arg_name="timer",
    run_on_startup=False,
    use_monitor=True,
)
def ingest_opensky_states(timer: func.TimerRequest) -> None:
    """Retrieve one OpenSky snapshot and upload it to the raw container.

    ``run_on_startup`` is false so starting the host does not call OpenSky.
    The schedule comes from the OPENSKY_SCHEDULE app setting.
    """
    if getattr(timer, "past_due", False):
        logger.warning("OpenSky ingestion timer is past due. Running this occurrence once.")
    run_scheduled_ingestion()
