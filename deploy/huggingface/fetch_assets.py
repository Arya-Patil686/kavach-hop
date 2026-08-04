#!/usr/bin/env python
"""Pull the corpus and trained weights into a Space image at build time.

Run from the Dockerfile, not at startup. Fetching at startup would put a
~250 MB download on the critical path of the first request after the Space
sleeps, and that first request is the one a judge makes.

Expects a Hugging Face dataset repository laid out the way this project's
directories already are:

    data/raw/train_data.csv
    data/raw/test_data.csv
    data/models/forecaster.pt
    artifacts/*.json

Set HF_DATASET_REPO (for example ``Arya-Patil686/kavach-assets``). Set HF_TOKEN
as well only if that dataset is private.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("KAVACH_ROOT", Path(__file__).resolve().parent))

# Everything the API needs to answer a request. The artefacts are included
# because the interface renders the replay, calibration and ceiling panels
# straight from them; without those the deployment is a decision engine with no
# evidence attached.
WANTED = [
    "data/raw/train_data.csv",
    "data/models/forecaster.pt",
    "artifacts/replay.json",
    "artifacts/replay_trace.json",
    "artifacts/information_ceiling.json",
    "artifacts/calibration.json",
    "artifacts/demo_narrative.json",
    "artifacts/zero_miss_sweep.json",
    "artifacts/baseline.json",
    "artifacts/forecaster.json",
]


def main() -> int:
    repo = os.environ.get("HF_DATASET_REPO", "").strip()
    if not repo:
        print("HF_DATASET_REPO is not set; refusing to build an image that "
              "would start up with no model and serve 503 to everything.",
              file=sys.stderr)
        return 1

    from huggingface_hub import hf_hub_download

    token = os.environ.get("HF_TOKEN") or None
    for name in WANTED:
        target = ROOT / name
        target.parent.mkdir(parents=True, exist_ok=True)
        path = hf_hub_download(
            repo_id=repo, repo_type="dataset", filename=name, token=token
        )
        # Copy rather than symlink: the hub cache layer is not guaranteed to
        # survive into the final image.
        target.write_bytes(Path(path).read_bytes())
        print(f"  {name}  ({target.stat().st_size / 1e6:.1f} MB)")

    print("\nAssets in place.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
