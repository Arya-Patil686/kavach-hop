# KAVACH API on a Hugging Face Space (Docker SDK, free CPU tier).
#
# The free CPU tier gives 2 vCPU and 16 GB of RAM. The API's resident set with
# the corpus and both ensembles loaded is ~1.65 GB, so memory is not the
# constraint here -- the constraint is cold start after the Space sleeps.
#
# Weights and corpus are NOT baked into this image. They are pulled from a
# Hugging Face dataset repository at build time, because:
#   * the ESA corpus is ~233 MB and belongs to ESA, not to this project;
#   * rebuilding the ensemble in CI would add ~25 minutes to every deploy;
#   * fetching at *startup* rather than build time would put that download on
#     the critical path of the first request after a sleep, which is exactly
#     the latency this deployment is being judged on.
FROM python:3.12-slim

# Spaces run as uid 1000 and only $HOME is writable.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    KAVACH_ROOT=/home/user/app \
    PYTHONUNBUFFERED=1 \
    # Keep torch single-threaded: 2 vCPU shared with uvicorn, and the model is
    # small enough that thread pool overhead costs more than it saves.
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

WORKDIR $HOME/app

COPY --chown=user backend/pyproject.toml backend/pyproject.toml
COPY --chown=user backend/kavach backend/kavach

# CPU-only torch: the default wheel drags in ~2 GB of CUDA that a CPU Space can
# never use, and Spaces cap image size.
RUN pip install --no-cache-dir --user \
      --extra-index-url https://download.pytorch.org/whl/cpu \
      -e "backend" \
 && pip install --no-cache-dir --user "huggingface_hub>=0.23"

# Pull the corpus and the trained ensemble from a public dataset repo. Set as
# an ENV rather than a build ARG: Space variables are not reliably threaded
# into the build, and a build arg that silently arrives empty would produce an
# image that starts up with no model and serves 503 to everything.
ENV HF_DATASET_REPO=aryapatil/kavach-assets
COPY --chown=user deploy/huggingface/fetch_assets.py fetch_assets.py
RUN python fetch_assets.py

EXPOSE 7860
CMD ["uvicorn", "kavach.api.main:app", "--app-dir", "backend", \
     "--host", "0.0.0.0", "--port", "7860"]
