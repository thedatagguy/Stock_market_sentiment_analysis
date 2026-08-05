"""CLI: `python -m src.ingestion`"""

import logging

from src.ingestion.load import run_ingestion

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run_ingestion()
