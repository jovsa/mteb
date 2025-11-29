#!/usr/bin/env python3
"""
Script to run code retrieval benchmarks using MTEB.

This script evaluates a model on the MTEB(Code, v1) benchmark which includes
12 code retrieval tasks covering various programming languages and scenarios.
"""

import argparse
import logging
import sys
from pathlib import Path

import torch

import mteb
from mteb.cache import ResultCache

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    """Main function to run code benchmark evaluation."""
    parser = argparse.ArgumentParser(
        description="Run code retrieval benchmarks on MTEB(Code, v1)"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Model to use for evaluation (default: sentence-transformers/all-MiniLM-L6-v2)",
    )
    parser.add_argument(
        "--output-folder",
        type=str,
        default="results/code_benchmark",
        help="Output folder for results (default: results/code_benchmark)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (cuda/cpu). If not specified, auto-detects based on availability.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size for encoding (optional)",
    )
    parser.add_argument(
        "--overwrite-strategy",
        type=str,
        default="only-missing",
        choices=["always", "never", "only-missing", "only-cache"],
        help="Strategy for overwriting existing results (default: only-missing)",
    )

    args = parser.parse_args()

    # Auto-detect device if not specified
    if args.device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Auto-detected device: {device}")
    else:
        device = args.device
        logger.info(f"Using device: {device}")

    # Create output folder if it doesn't exist
    output_path = Path(args.output_folder)
    output_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"Results will be saved to: {output_path.absolute()}")

    try:
        # Load model
        logger.info(f"Loading model: {args.model}")
        model = mteb.get_model(args.model, device=device)
        logger.info("✓ Model loaded successfully")

        # Get benchmark
        logger.info("Loading MTEB(Code, v1) benchmark...")
        benchmark = mteb.get_benchmark("MTEB(Code, v1)")
        logger.info(f"✓ Benchmark loaded with {len(benchmark.tasks)} tasks")

        # Log task names
        task_names = [task.metadata.name for task in benchmark.tasks]
        logger.info(f"Tasks to evaluate: {', '.join(task_names)}")

        # Prepare encode kwargs
        encode_kwargs = {}
        if args.batch_size is not None:
            encode_kwargs["batch_size"] = args.batch_size
            logger.info(f"Using batch size: {args.batch_size}")

        # Create result cache
        cache = ResultCache(cache_path=str(output_path))
        logger.info(f"Result cache initialized at: {output_path.absolute()}")

        # Run evaluation
        logger.info("Starting evaluation...")
        logger.info("=" * 80)

        results = mteb.evaluate(
            model=model,
            tasks=benchmark.tasks,
            cache=cache,
            overwrite_strategy=args.overwrite_strategy,
            encode_kwargs=encode_kwargs if encode_kwargs else None,
            show_progress_bar=True,
        )

        logger.info("=" * 80)
        logger.info("✓ Evaluation completed successfully!")

        # Print summary
        logger.info("\n" + "=" * 80)
        logger.info("EVALUATION SUMMARY")
        logger.info("=" * 80)
        logger.info(f"Model: {args.model}")
        logger.info(f"Benchmark: MTEB(Code, v1)")
        logger.info(f"Number of tasks evaluated: {len(results.task_results)}")
        logger.info(f"Results saved to: {output_path.absolute()}")

        # Print per-task results
        logger.info("\nPer-task results:")
        for task_result in results.task_results:
            task_name = task_result.task_name
            score = task_result.get_score()
            logger.info(f"  {task_name}: {score:.4f}")

        logger.info("=" * 80)

    except KeyboardInterrupt:
        logger.warning("\nEvaluation interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error during evaluation: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

