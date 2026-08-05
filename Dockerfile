# Pipeline image: runs any stage as `python -m src.<stage>`.
#
# torch is pinned to the CPU wheel in pyproject.toml -- the models are tiny and
# the CUDA wheel would add ~2GB for no benefit.

FROM python:3.11-slim-bookworm

WORKDIR /app

# Dependency layer first: copying only the spec + lock means editing source below
# does not invalidate this slow layer.
COPY pyproject.toml uv.lock ./
RUN pip install --no-cache-dir uv \
    && uv sync --frozen --no-dev --no-install-project

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

# Bake in the VADER lexicon so the sentiment stage needs no network at runtime.
#
# NLTK_DISABLE_IMPORT_SECURITY is needed because the venv lives at /app/.venv,
# under WORKDIR, so nltk's CWD-hijacking guard blocks its own dependencies. Same
# root cause and fix as _safe_nltk_import() in src/sentiment/score.py; the
# guard's suggested PYTHONSAFEPATH remedy does not work, since it checks where
# files live rather than sys.path.
RUN NLTK_DISABLE_IMPORT_SECURITY=1 \
    python -c "import nltk; nltk.download('vader_lexicon', quiet=True)"

# Source and config change often -> copied last so the deps layer stays cached.
COPY src/ ./src/
COPY params.yaml dvc.yaml ./

# Editable-install so `import src` resolves from site-packages rather than the
# working directory (see src/sentiment/score.py for why that matters to nltk).
RUN uv pip install --no-deps -e .

CMD ["python", "-m", "src.training"]
