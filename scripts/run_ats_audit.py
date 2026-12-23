#!/usr/bin/env python3
"""Run external ATS capability & HTTP contract audit and save JSON/CSV artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from semantic_skill_explorer.ats.benchmark import run_ats_audit


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit external ATS REST API capabilities (Harly, Frappe HR, Zoho Recruit, OpenCATS) "
            "using strictly synthetic PII-free Italian CVs."
        )
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Attempt live API checks for ATS systems whose env credentials are set (default: mocked contracts).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write ats_benchmark.json and ats_benchmark.csv (default: results/experiments).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    result = run_ats_audit(allow_live=args.live, output_dir=args.output_dir)
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))
    print(f"Saved JSON: {result['output_files']['json']}")
    print(f"Saved CSV:  {result['output_files']['csv']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
