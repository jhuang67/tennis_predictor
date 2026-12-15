"""Command line: `tennis-predictor download | build | serve`."""

from __future__ import annotations

import argparse
from pathlib import Path

from . import config, data, pipeline


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tennis-predictor")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("download", help="download the pinned ATP data")

    b = sub.add_parser("build", help="features + walk-forward backtest + final model")
    b.add_argument("--backend", default=config.BacktestConfig().backend,
                   choices=["lightgbm", "sklearn"])
    b.add_argument("--window", default="expanding", choices=["expanding", "sliding"])
    b.add_argument("--window-years", type=int, default=8)
    b.add_argument("--first-test-year", type=int, default=2015)
    b.add_argument("--train-start-year", type=int, default=2002)
    b.add_argument("--skip-backtest", action="store_true")
    b.add_argument("--out", type=Path, default=config.ARTIFACT_DIR)

    s = sub.add_parser("serve", help="run the API locally")
    s.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    if args.command == "download":
        data.download()
    elif args.command == "build":
        cfg = config.BacktestConfig(
            window=args.window, window_years=args.window_years,
            first_test_year=args.first_test_year, train_start_year=args.train_start_year,
            backend=args.backend,
        )
        pipeline.build_artifacts(data.load_matches(), data.load_rankings(), data.load_players(),
                                 cfg, args.out, run_backtest=not args.skip_backtest)
    elif args.command == "serve":
        import uvicorn

        uvicorn.run("tennis_predictor.api:app", host="0.0.0.0", port=args.port)


if __name__ == "__main__":
    main()
