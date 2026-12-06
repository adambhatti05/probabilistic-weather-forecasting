"""One command that regenerates every number and figure used in the report.

    python -m src.reproduce              # download (cached), validate, back-test, collect
    python -m src.reproduce --offline    # no network: reuse data/raw and data/processed
    python -m src.reproduce --strategy strategy.local.json

Steps
-----
1. ``src.build_dataset``    observations, forecast archive, live Kalshi markets
2. ``src.kalshi_history``   historical Kalshi quotes at the decision times
3. ``src.validate_model``   rolling-origin validation of the probability model
4. ``src.market_backtest``  model vs market, betting rule, five-bet game replay
5. collect                  copy tables and figures to ``reports/`` and write
                            ``reports/RESULTS.md`` with the headline numbers

A first full run takes about an hour, almost all of it rate-limited
downloads; later runs reuse the cache and take about ten minutes.
``reports/`` is git-ignored because it contains betting results.

The back-test is deterministic given the downloaded data (bootstrap seeds are
fixed). New days keep arriving, so pass ``--end`` to freeze the sample at the
date used in the report.
"""
from __future__ import annotations

import argparse
import platform
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src import betting, build_dataset, kalshi_history, market_backtest, validate_model
from src.config import DEFAULT_BET_MODEL, PROCESSED_DATA_DIR
from src.validate_model import BEST_MODEL

REPORT_DIR = "reports"
ARTIFACTS = [
    "validation_summary.csv", "validation_calibration.png",
    "market_scores.csv", "market_score_differences.csv", "market_calibration.csv", "settlement_agreement.csv",
    "bet_backtest_summary.csv", "bet_backtest.csv", "bet_sensitivity.csv",
    "game_simulation.csv", "game_simulation_summary.csv",
    "market_calibration.png", "market_brier_by_time.png", "market_bet_profit.png", "market_game_bankroll.png",
]


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"


def _markdown(frame: pd.DataFrame, digits: int = 3) -> str:
    """Small dependency-free markdown table."""
    def cell(value):
        if isinstance(value, float):
            return "" if pd.isna(value) else f"{value:.{digits}f}"
        return str(value)

    header = "| " + " | ".join(map(str, frame.columns)) + " |"
    rule = "| " + " | ".join("---" for _ in frame.columns) + " |"
    body = ["| " + " | ".join(cell(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def write_results(processed: Path, report: Path, strategy: betting.Strategy, strategy_source: str, model_name: str = "empirical_gfs") -> Path:
    """Headline tables in one readable file, with enough context to cite them."""
    read = lambda name: pd.read_csv(processed / name)  # noqa: E731
    lines = [
        "# Results", "",
        f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by `python -m src.reproduce` "
        f"(commit {_git_commit()}, Python {platform.python_version()}, pandas {pd.__version__}).", "",
        f"Strategy parameters: {strategy_source}. Decision time {strategy.decision} EST. "
        f"Hold-out period starts {market_backtest.HOLDOUT_START}.", "",
    ]
    validation = read("validation_summary.csv")
    lines += ["## 1. Model against outcomes (rolling-origin validation)", "",
              _markdown(validation[validation["model_name"].isin(["climatology", "naive_sd3", "empirical_gfs", BEST_MODEL])]), "",
              f"The market comparison uses `{model_name}`. The default betting model is `{DEFAULT_BET_MODEL}`.", ""]
    if (processed / "settlement_agreement.csv").exists():
        lines += ["## 2. Does our truth series match Kalshi's settlements?", "", _markdown(read("settlement_agreement.csv")), ""]
    scores, differences = read("market_scores.csv"), read("market_score_differences.csv")
    lines += ["## 3. Model against market (Brier per contract bin; lower is better)", ""]
    for quotes, title in (("tight", f"Events where every bin was quoted with a spread of at most {market_backtest.TIGHT_SPREAD:.2f}"),
                          ("all", "All events (includes thin early markets with very wide quotes)")):
        part = scores[scores["quotes"] == quotes]
        pivot = part.pivot(index="decision", columns="source", values="brier").reindex(list(kalshi_history.DECISION_TIMES))
        pivot = pivot[[source for source in market_backtest.SOURCES if source in pivot.columns]]
        pivot.insert(0, "events", part.groupby("decision")["events"].first())
        lines += [f"{title}:", "", _markdown(pivot.reset_index(), 4), ""]
    lines += ["`model_basic` is the NBM/GFS baseline (`empirical_gfs`). Without `--experimental` it coincides with `model`.", "",
              f"Paired differences at {strategy.decision}, tightly quoted events (negative = first is better):", "",
              _markdown(differences[(differences["decision"] == strategy.decision) & (differences["quotes"] == "tight")]
                        .drop(columns=["decision", "quotes"]), 4), ""]
    lines += ["## 4. Betting rule on past events", "", _markdown(read("bet_backtest_summary.csv")), ""]
    if (processed / "game_simulation_summary.csv").exists():
        lines += ["## 5. Five-bet game replayed on past two-week windows", "", _markdown(read("game_simulation_summary.csv")), ""]
    lines += ["## Figures", "", "- `validation_calibration.png`: reliability of the model alone",
              "- `market_calibration.png`: reliability of model, market and blend",
              "- `market_brier_by_time.png`: Brier score by decision time",
              "- `market_bet_profit.png`: cumulative profit of the betting rule",
              "- `market_game_bankroll.png`: final bankroll over replayed five-bet games", ""]
    path = report / "RESULTS.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--experimental", action="store_true", help="include LAMP/ASOS research comparison")
    parser.add_argument("--offline", action="store_true", help="skip the downloads and reuse existing data files")
    parser.add_argument("--strategy", default=None, help="strategy JSON (default: strategy.local.json if present)")
    parser.add_argument("--end", default=None, help="last target day to include, YYYY-MM-DD (freezes the sample)")
    parser.add_argument("--report-dir", default=REPORT_DIR)
    args = parser.parse_args(argv)

    processed, report = Path(PROCESSED_DATA_DIR), Path(args.report_dir)
    strategy, strategy_source = betting.load_strategy(args.strategy)
    end = ["--end", args.end] if args.end else []
    strategy_args = ["--strategy", args.strategy] if args.strategy else []

    model_args = ["--experimental"] if args.experimental else []
    if not args.offline:
        print("=== 1/5 build_dataset ===")
        build_dataset.main(["--expanded"] if args.experimental else [])
        print("\n=== 2/5 kalshi_history ===")
        kalshi_history.main(end)
    else:
        print("=== 1-2/5 downloads skipped (--offline) ===")
    print("\n=== 3/5 validate_model ===")
    validate_model.main(end + model_args)
    print("\n=== 4/5 market_backtest ===")
    market_backtest.main(strategy_args + end + model_args)

    print("\n=== 5/5 collect ===")
    report.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in ARTIFACTS:
        if (processed / name).exists():
            shutil.copy2(processed / name, report / name)
            copied.append(name)
    results = write_results(processed, report, strategy, strategy_source, BEST_MODEL if args.experimental else "empirical_gfs")
    print(f"Copied {len(copied)} files to {report}/ and wrote {results}")


if __name__ == "__main__":
    main()
