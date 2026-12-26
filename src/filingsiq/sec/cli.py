"""Command-line arguments shared by the SEC commands."""

import argparse
from pathlib import Path

from filingsiq.sec.filings import COMPANIES


def parse_args(
    description: str, default_output_dir: Path, argv: list[str] | None = None
) -> argparse.Namespace:
    """Parse `[TICKER ...] [--output-dir DIR]`. No tickers means all companies."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "tickers",
        nargs="*",
        type=str.upper,
        metavar="TICKER",
        help=f"any of {', '.join(COMPANIES)} (default: all)",
    )
    parser.add_argument("--output-dir", type=Path, default=default_output_dir)
    args = parser.parse_args(argv)
    unknown = [ticker for ticker in args.tickers if ticker not in COMPANIES]
    if unknown:
        parser.error(f"unsupported ticker: {', '.join(unknown)}")
    args.tickers = args.tickers or list(COMPANIES)
    return args
