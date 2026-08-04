# Deploying KAVACH

Two halves, deployed separately: the API on a Hugging Face Space, the interface
on Vercel pointed at it.

## Why this split

The API needs the 233 MB ESA corpus and a 5 MB PyTorch ensemble resident to
answer a single request. Measured resident set with everything loaded:
**1.65 GB**. That rules out the 512 MB free tiers (Render, Fly, Railway) but sits
comfortably inside a Hugging Face Space's free CPU tier, which provides 2 vCPU
and 16 GB.

The interface is a static bundle and belongs on a CDN.

## What the numbers actually are

| | measured |
|---|---|
| API resident set, fully loaded | 1.65 GB |
| Corpus on disk | 233 MB (`train_data.csv`) |
| Ensemble on disk | 5 MB |
| Our own startup work | ~2 s (CSV parse dominates) |
| Local cold start, launch to first answer | 8.4 s |

The risk in a hosted deployment is not memory and not our code. It is the
container cold start after a free-tier Space sleeps, which is outside our
control and has to be measured on the deployed instance rather than predicted.

## 1. Assets

The corpus and weights are deliberately not in the git repository, so they are
uploaded once to a Hugging Face **dataset** repo and pulled into the Space image
at build time:

```bash
pip install "huggingface_hub[cli]"
hf auth login
hf upload <user>/kavach-assets data/raw/train_data.csv   data/raw/train_data.csv   --repo-type dataset
hf upload <user>/kavach-assets data/models/forecaster.pt data/models/forecaster.pt --repo-type dataset
hf upload <user>/kavach-assets artifacts artifacts --repo-type dataset
```

(`huggingface-cli` was removed in `huggingface_hub` 1.26; the command is `hf`.)

Build time, not startup: fetching at startup would put the download on the
critical path of the first request after a sleep, which is the request that
decides whether the deployment looks alive.

## 2. The Space

Create a Space with the **Docker** SDK on the free CPU tier, then copy in:

```
deploy/huggingface/Dockerfile   ->  Dockerfile
deploy/huggingface/fetch_assets.py
backend/                        ->  backend/
```

Space variables:

| name | value |
|---|---|
| `HF_DATASET_REPO` | `<user>/kavach-assets` |
| `KAVACH_ALLOWED_ORIGINS` | the Vercel production URL |
| `KAVACH_ALLOWED_ORIGIN_REGEX` | `https://kavach-.*\.vercel\.app` for previews |

The API listens on 7860, which is what Spaces expect.

## 3. The interface

```bash
cd frontend
vercel --prod -e VITE_API_BASE=https://<user>-kavach.hf.space/api
```

`VITE_API_BASE` is read in `src/lib/api.js` and defaults to `/api`, which is
what the local proxy serves, so nothing changes for local development.

## 4. Verify it rather than assume it

A build that succeeds is not a deployment that works. Against the deployed URL:

```bash
curl -s https://<space>.hf.space/api/health          # expect status: ok
curl -s https://<space>.hf.space/api/events?limit=3  # expect real event ids
```

Then walk the demonstration in a browser: land on the demo event, scrub to the
flip, apply the burn, drag the budget to the contrast point, break the
abstention gate and recover, re-execute an audit record and run the tamper
drill, play the replay. Time the first request after the Space has been idle —
that is the number that matters, and it is the one a judge experiences.
