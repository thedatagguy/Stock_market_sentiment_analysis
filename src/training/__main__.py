"""CLI: `python -m src.training`"""

import logging

from src.training.train import run_benchmark

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    run_benchmark()
