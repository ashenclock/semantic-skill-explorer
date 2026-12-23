#!/usr/bin/env python3
"""Run the reproducible Task A + Task B + Ablation evaluation suite and generate figures."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from semantic_skill_explorer.evaluation.runner import run_evaluation_suite


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the leakage-free Italian skill evidence benchmark (University vs Research tracks), "
            "all 8 controlled ablations, optional contrastive smoke test, and publication figures."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional YAML profile (e.g. configs/apple_mlx.yaml or configs/rtx4060_8gb.yaml).",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Fast lexical/Word2Vec mode: skips neural models, reranker, and contrastive smoke test.",
    )
    parser.add_argument(
        "--include-neural",
        dest="include_neural",
        action="store_true",
        default=None,
        help="Include pretrained dense bi-encoders, hybrid RRF, and MLX embeddings when available.",
    )
    parser.add_argument(
        "--no-neural",
        dest="include_neural",
        action="store_false",
        help="Disable neural models (mark them honestly as pending).",
    )
    parser.add_argument(
        "--include-reranker",
        action="store_true",
        default=False,
        help="Enable optional cross-encoder reranking (hybrid_rrf_rerank).",
    )
    parser.add_argument(
        "--smoke-train",
        dest="smoke_train",
        action="store_true",
        default=None,
        help="Run a short dev-only contrastive fine-tuning smoke test.",
    )
    parser.add_argument(
        "--no-smoke-train",
        dest="smoke_train",
        action="store_false",
        help="Skip contrastive fine-tuning smoke test.",
    )
    parser.add_argument(
        "--no-test",
        action="store_true",
        help="Evaluate strictly on dev_cv folds without touching test_heldout.",
    )
    parser.add_argument(
        "--bootstrap-resamples",
        type=int,
        default=None,
        help="Override number of grouped bootstrap resamples (default from config: 1000).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)

    if args.fast:
        include_neural = False if args.include_neural is None else args.include_neural
        smoke_train = False if args.smoke_train is None else args.smoke_train
        include_reranker = args.include_reranker
    else:
        include_neural = True if args.include_neural is None else args.include_neural
        smoke_train = include_neural if args.smoke_train is None else args.smoke_train
        include_reranker = args.include_reranker

    summary = run_evaluation_suite(
        config_path=args.config,
        include_neural=include_neural,
        include_reranker=include_reranker,
        run_training_smoke=smoke_train,
        eval_on_test=not args.no_test,
        bootstrap_resamples=args.bootstrap_resamples,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
