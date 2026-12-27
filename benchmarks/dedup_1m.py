from __future__ import annotations

import argparse
import json
from pathlib import Path

from mathfactory.benchmark import run_dedup_benchmark, write_benchmark_result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1_000_000)
    parser.add_argument("--batch-size", type=int, default=1_000)
    parser.add_argument(
        "--workdir",
        type=Path,
        default=Path("benchmarks/work"),
        help="temporary working directory for the SQLite database",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/dedup_1m.json"),
    )
    parser.add_argument("--keep-database", action="store_true")
    parser.add_argument(
        "--pipeline-probe-count",
        type=int,
        default=100_000,
        help="candidates for the run_generation() scaling probe (0 disables)",
    )
    args = parser.parse_args()

    result = run_dedup_benchmark(
        count=args.count,
        batch_size=args.batch_size,
        workdir=args.workdir,
        keep_database=args.keep_database,
        pipeline_probe_count=args.pipeline_probe_count,
    )
    output = write_benchmark_result(result, args.output)
    print(json.dumps(result, indent=2))
    print(f"Benchmark result written to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
