"""Scheduled catalogue screening (Celery).

Screening the public catalogue is slow, periodic and entirely independent of
any user request, which is exactly the shape of work that must not sit on the
request path. A registered spacecraft is re-screened on a schedule, and the
resulting close approaches are assessed and stored for the interface to read.

The beat schedule is deliberately conservative. Celestrak republishes element
sets a few times a day, so screening more often than that burns CPU to
recompute the same answer from the same inputs.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

from celery import Celery
from celery.schedules import crontab

REDIS_URL = os.environ.get("KAVACH_REDIS_URL", "redis://localhost:6379/0")

app = Celery("kavach", broker=REDIS_URL, backend=REDIS_URL)

app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    # A screening run over the full catalogue can legitimately take minutes;
    # without a ceiling a wedged run would hold a worker forever.
    task_time_limit=1800,
    task_soft_time_limit=1500,
    worker_max_tasks_per_child=20,
)

app.conf.beat_schedule = {
    "refresh-catalogue": {
        "task": "kavach.worker.tasks.refresh_catalogue",
        "schedule": crontab(minute=0, hour="*/6"),
    },
    "screen-registered-spacecraft": {
        "task": "kavach.worker.tasks.screen_all",
        "schedule": crontab(minute=30, hour="*/6"),
    },
}


@app.task(name="kavach.worker.tasks.refresh_catalogue")
def refresh_catalogue(group: str = "active") -> dict:
    """Re-download the public GP catalogue."""
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    script = root / "scripts" / "fetch_catalogue.py"

    completed = subprocess.run(
        [sys.executable, str(script), "--group", group],
        capture_output=True,
        text=True,
        timeout=600,
    )
    return {
        "ok": completed.returncode == 0,
        "stdout": completed.stdout[-2000:],
        "stderr": completed.stderr[-2000:],
        "at": datetime.now(timezone.utc).isoformat(),
    }


@app.task(name="kavach.worker.tasks.screen_spacecraft")
def screen_spacecraft(norad_id: int, threshold_km: float = 25.0, span_days: float = 7.0) -> dict:
    """Screen one registered spacecraft against the catalogue."""
    from pathlib import Path

    from ..astro.propagation import parse_tle_catalogue
    from ..astro.screening import ScreeningConfig, screen

    root = Path(__file__).resolve().parents[3]
    catalogue = root / "data" / "catalogue" / "active_latest.tle"
    if not catalogue.exists():
        return {"ok": False, "error": "no catalogue on disk"}

    elements = parse_tle_catalogue(catalogue.read_text())
    by_id = {e.norad_id: e for e in elements}
    primary = by_id.get(norad_id)
    if primary is None:
        return {"ok": False, "error": f"NORAD {norad_id} not in catalogue"}

    approaches = screen(
        primary,
        [e for e in elements if e.norad_id != norad_id],
        datetime.now(timezone.utc),
        ScreeningConfig(threshold_km=threshold_km, span_days=span_days),
    )

    return {
        "ok": True,
        "norad_id": norad_id,
        "n_close_approaches": len(approaches),
        "closest_km": approaches[0].miss_distance_km if approaches else None,
        "at": datetime.now(timezone.utc).isoformat(),
    }


@app.task(name="kavach.worker.tasks.screen_all")
def screen_all() -> dict:
    """Screen every registered spacecraft."""
    from ..api.state import get_state

    state = get_state()
    results = [screen_spacecraft(norad_id) for norad_id in state.spacecraft]
    return {"n_spacecraft": len(results), "results": results}
