"""CLI: `python -m src.features`"""

import logging

from src.features.build import run_features

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run_features()
