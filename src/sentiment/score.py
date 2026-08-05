"""Per-tweet sentiment scoring with VADER."""

from __future__ import annotations

import contextlib
import logging
import os
import re
import sys
import unicodedata

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_NLTK_SECURITY_ENV = "NLTK_DISABLE_IMPORT_SECURITY"

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"@\w+")
_WHITESPACE_RE = re.compile(r"\s+")


@contextlib.contextmanager
def _safe_nltk_import():
    """Make `import nltk` work when the venv lives inside the project directory.

    nltk ships an import hook that blocks any import it triggers whose file sits
    under the working directory (guarding against a stray module shadowing one of
    its dependencies). With uv the venv is `<project>/.venv`, so every
    site-package trips it and nltk cannot import at all from the repo root. The
    hook's suggested `-P` / PYTHONSAFEPATH fix does not help -- it changes
    sys.path, while the hook checks where files physically live.

    So: drop the CWD from sys.path (which removes the actual hijacking risk --
    `src` is installed editable and resolves without it), then disable the now
    redundant hook for the duration of the import.
    """
    cwd = os.getcwd()
    removed = [p for p in sys.path if p in ("", ".", cwd)]
    for p in removed:
        sys.path.remove(p)

    sentinel = object()
    previous = os.environ.get(_NLTK_SECURITY_ENV, sentinel)
    os.environ[_NLTK_SECURITY_ENV] = "1"
    try:
        yield
    finally:
        sys.path[:0] = removed
        if previous is sentinel:
            os.environ.pop(_NLTK_SECURITY_ENV, None)
        else:
            os.environ[_NLTK_SECURITY_ENV] = previous  # type: ignore[arg-type]


def clean_tweet(text: str) -> str:
    """Strip URLs and @mentions; keep cashtags and hashtags as plain words.

    NFKD normalisation flattens the smart quotes and unicode look-alikes that a
    lexicon lookup would otherwise miss.
    """
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    text = text.replace("$", "").replace("#", "")
    return _WHITESPACE_RE.sub(" ", text).strip()


def score_tweets(tweets: pd.DataFrame) -> pd.DataFrame:
    """Add a VADER `score` column (compound, in [-1, 1]) to a tweet frame."""
    with _safe_nltk_import():
        import nltk
        from nltk.sentiment.vader import SentimentIntensityAnalyzer

    try:
        analyzer = SentimentIntensityAnalyzer()
    except LookupError:
        logger.info("vader_lexicon not found; downloading")
        nltk.download("vader_lexicon", quiet=True)
        analyzer = SentimentIntensityAnalyzer()

    texts = tweets["text"].map(clean_tweet)
    scores = np.array(
        [analyzer.polarity_scores(t)["compound"] for t in texts], dtype=np.float32
    )

    out = tweets.reset_index(drop=True).copy()
    out["score"] = scores
    logger.info("scored %d tweets (mean %.3f)", len(out), float(scores.mean()))
    return out
