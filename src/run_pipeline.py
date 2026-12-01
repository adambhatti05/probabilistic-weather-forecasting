"""One command for the daily routine: refresh data, then print probabilities.

    python -m src.run_pipeline

Equivalent to ``python -m src.build_dataset`` followed by
``python -m src.predict``. Run ``python -m src.validate_model`` separately
when you want the back-test numbers; it takes a few minutes.
"""
from src import build_dataset, predict


def main():
    build_dataset.main([])
    predict.main([])


if __name__ == "__main__":
    main()
