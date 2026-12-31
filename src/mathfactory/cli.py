"""Command-line interface for local generation, testing, and auditing."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from .audit import load_manifests
from .metrics import aggregate_manifests
from .pipeline import (
    GenerationConfig,
    default_worker_count,
    run_generation,
    run_selftest,
)
from .registry import generator_ids, load_builtin_plugins, verifier_ids


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, sort_keys=True)


def configure_logging(*, json_logs: bool, level: str) -> None:
    handler = logging.StreamHandler()
    if json_logs:
        handler.setFormatter(JsonFormatter())
    else:
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level.upper())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mathfactory",
        description="Deterministic synthetic mathematics factory",
    )
    parser.add_argument("--json-logs", action="store_true", help="emit structured logs")
    parser.add_argument("--log-level", default="INFO", help="logging level")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list-plugins", help="list registered generators and verifiers")

    selftest = subparsers.add_parser("selftest", help="fuzz generators and verifiers")
    selftest.add_argument("--samples", type=int, default=1000)
    selftest.add_argument("--seed", type=int, default=0)
    selftest.add_argument("--difficulty", type=int, choices=range(1, 11))
    selftest.add_argument("--generator", action="append", dest="generators")

    generate = subparsers.add_parser("generate", help="generate and export verified rows")
    generate.add_argument("--count", type=int, default=100, help="rows attempted per generator")
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--workers", type=int, default=default_worker_count())
    generate.add_argument("--difficulty", type=int, choices=range(1, 11))
    generate.add_argument("--generator", action="append", dest="generators")
    generate.add_argument("--output", type=Path, default=Path("outputs/tier1"))
    generate.add_argument("--manifest-dir", type=Path, default=Path("audits/generation"))
    generate.add_argument(
        "--dedup-backend",
        choices=("memory", "sqlite"),
        default="memory",
    )
    generate.add_argument("--dedup-path", type=Path)
    generate.add_argument("--framing-cap", type=int, default=5)
    generate.add_argument("--shard-size", type=int, default=100_000)
    generate.add_argument(
        "--task-batch-size",
        type=int,
        default=10_000,
        help="candidates per dedup transaction and shard (capped by --shard-size)",
    )
    generate.add_argument("--run-id")
    generate.add_argument(
        "--skip-selftest",
        action="store_true",
        help="skip the 1,000-case preflight generator/verifier self-test",
    )
    generate.add_argument("--selftest-samples", type=int, default=1000)

    verify = subparsers.add_parser("verify", help="verify a candidate against a JSON row")
    verify.add_argument("--row", type=Path, required=True)
    verify.add_argument("--candidate", required=True)

    dashboard = subparsers.add_parser("dashboard", help="summarize run manifests")
    dashboard.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path("audits/generation"),
    )

    check_splits = subparsers.add_parser(
        "check-splits",
        help="check train/test structure isolation across exported Parquet shards",
    )
    check_splits.add_argument("--dataset-root", type=Path, required=True)

    preset = subparsers.add_parser(
        "preset",
        help="generate a named Hugging Face release preset",
    )
    preset.add_argument("name", choices=("1m_text", "1m_multimodal", "10m", "50m"))
    preset.add_argument("--output", type=Path, default=Path("release"))
    preset.add_argument("--target-rows", type=int)
    preset.add_argument("--chunk-size", type=int, default=500_000)
    preset.add_argument("--run-id")
    preset.add_argument("--seed", type=int, default=0)
    preset.add_argument("--workers", type=int, default=default_worker_count())

    audit_release_parser = subparsers.add_parser(
        "audit-release",
        help="audit a generated Parquet release and write its dataset card",
    )
    audit_release_parser.add_argument("directory", type=Path)
    audit_release_parser.add_argument("--rlvr-samples", type=int, default=1000)
    audit_release_parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(json_logs=args.json_logs, level=args.log_level)
    load_builtin_plugins()

    if args.command == "list-plugins":
        print(json.dumps({"generators": generator_ids(), "verifiers": verifier_ids()}, indent=2))
        return 0

    if args.command == "selftest":
        selected = tuple(args.generators or generator_ids())
        reports = [
            run_selftest(
                generator_id=generator_id,
                samples=args.samples,
                master_seed=args.seed,
                difficulty=args.difficulty,
            )
            for generator_id in selected
        ]
        print(json.dumps([report.to_dict() for report in reports], indent=2))
        return 0 if all(report.passed for report in reports) else 1

    if args.command == "generate":
        config = GenerationConfig(
            master_seed=args.seed,
            count_per_generator=args.count,
            generator_ids=tuple(args.generators or ()),
            difficulty=args.difficulty,
            workers=args.workers,
            output_dir=args.output,
            manifest_dir=args.manifest_dir,
            dedup_backend=args.dedup_backend,
            dedup_path=args.dedup_path,
            framing_cap=args.framing_cap,
            rows_per_shard=args.shard_size,
            task_batch_size=args.task_batch_size,
            require_selftest=not args.skip_selftest,
            selftest_samples=args.selftest_samples,
        )
        run = run_generation(config, run_id=args.run_id)
        print(
            json.dumps(
                {
                    "run_id": run.run_id,
                    "manifest": run.manifest_path.as_posix(),
                    "outputs": [path.as_posix() for path in run.output_files],
                    "stats": run.stats.to_dict(),
                },
                indent=2,
            )
        )
        return 0 if run.stats.verified else 1

    if args.command == "verify":
        from mathfactory_rlvr import verify_answer_details

        with args.row.open(encoding="utf-8") as handle:
            row = json.load(handle)
        result = verify_answer_details(row, args.candidate)
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1

    if args.command == "dashboard":
        manifests = load_manifests(args.manifest_dir)
        print(json.dumps(aggregate_manifests(manifests), indent=2))
        return 0

    if args.command == "check-splits":
        from .storage import validate_parquet_split_isolation

        files = sorted(args.dataset_root.rglob("*.parquet"))
        if not files:
            print(json.dumps({"error": "no Parquet files found", "files": 0}))
            return 1
        result = validate_parquet_split_isolation(files)
        print(json.dumps(result, indent=2))
        return 0

    if args.command == "preset":
        from .presets import run_preset

        result = run_preset(
            args.name,
            output_dir=args.output,
            target_rows=args.target_rows,
            chunk_size=args.chunk_size,
            run_id=args.run_id,
            master_seed=args.seed,
            workers=args.workers,
        )
        print(json.dumps(result.to_dict(), indent=2))
        return 0 if result.rows else 1

    if args.command == "audit-release":
        from .release_audit import audit_release

        manifest = audit_release(
            args.directory,
            rlvr_samples=args.rlvr_samples,
            seed=args.seed,
        )
        print(
            json.dumps(
                {
                    "passed": manifest["passed"],
                    "rows": manifest["rows"],
                    "split_isolation": manifest["split_isolation"],
                    "rlvr": manifest["rlvr"],
                    "diagrams": manifest["diagrams"],
                    "manifest": (args.directory / "release_manifest.json").as_posix(),
                },
                indent=2,
            )
        )
        return 0 if manifest["passed"] else 1

    parser.error(f"unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
