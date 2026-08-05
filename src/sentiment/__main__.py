"""CLI: `python -m src.sentiment`"""

import logging

from src.sentiment.run import run_sentiment

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run_sentiment()
