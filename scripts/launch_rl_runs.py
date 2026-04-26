"""Launch one GRPO RL run from the SFT warm-start checkpoint.

The default run is a single experiment using the current RL settings:
learning rate 5e-4, KL beta 0.01, group size 4, batch size 1, 30 RL steps,
LoRA r=32, and temperature 0.8.

Default experiment:

    | run_id        | LR   | KL beta | seed |
    |---------------|------|--------:|-----:|
    | rl_run_01     | 5e-4 |    0.01 |   0  |

Each run writes its artifacts to ``logs/rl_runs/<run_id>/``. After the runs
finish (sequentially by default; ``--parallel`` if you override to multiple runs)
this script aggregates the per-run summaries into ``logs/rl_runs/runs_summary.md``
and ``logs/rl_runs/runs_summary.csv`` and produces a side-by-side reward curve
``logs/rl_runs/runs_reward_compare.png``.

Usage::

    SFT_CKPT_NAME=tinker://...checkpoints/sft_warmup \
        python -m fashionStoreEnv.scripts.launch_rl_runs --sft-ckpt-path "$SFT_CKPT_NAME"
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PACKAGE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_RUN_ROOT = PACKAGE_DIR / "logs" / "rl_runs"

try:
    from dotenv import load_dotenv

    load_dotenv(PACKAGE_DIR / ".env")
except ImportError:
    pass

logger = logging.getLogger(__name__)


@dataclass
class RunSpec:
    """One launcher run."""

    run_id: str
    learning_rate: float
    seed: int
    extra_args: list[str] = field(default_factory=list)


DEFAULT_RUNS: list[RunSpec] = [
    RunSpec(run_id="rl_run_01", learning_rate=5e-4, seed=0),
]


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sft-ckpt-path",
        default=os.getenv("SFT_CKPT_NAME"),
        help="Tinker checkpoint path of the SFT warmup. Falls back to SFT_CKPT_NAME env var.",
    )
    parser.add_argument(
        "--runs-root",
        default=str(DEFAULT_RUN_ROOT),
        help=f"Output root for per-run logs (default: {DEFAULT_RUN_ROOT}).",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=30,
        help="N_STEPS per run (default: 30).",
    )
    parser.add_argument(
        "--group-size",
        type=int,
        default=4,
        help="GRPO group size per rollout batch (default: 4).",
    )
    parser.add_argument(
        "--lrs",
        default=None,
        help="Optional comma-separated list to override the default single LR run.",
    )
    parser.add_argument(
        "--seeds",
        default=None,
        help="Optional comma-separated list to override the run seeds "
        "(must match length of --lrs if both provided).",
    )
    parser.add_argument(
        "--run-ids",
        default=None,
        help="Optional comma-separated list of run identifiers (matches --lrs length).",
    )
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Fire all runs in parallel subprocesses (default: sequential).",
    )
    parser.add_argument(
        "--max-parallel",
        type=int,
        default=2,
        help="Cap on simultaneous parallel runs when --parallel is set (default: 2).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the commands instead of executing them.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter to invoke (default: current sys.executable).",
    )
    return parser


def _resolve_runs(args: argparse.Namespace) -> list[RunSpec]:
    if args.lrs is None:
        return list(DEFAULT_RUNS)
    lrs = [float(item.strip()) for item in args.lrs.split(",") if item.strip()]
    seeds = (
        [int(item.strip()) for item in args.seeds.split(",")]
        if args.seeds
        else [0] * len(lrs)
    )
    if len(seeds) != len(lrs):
        raise ValueError("--lrs and --seeds must have the same length.")
    if args.run_ids:
        run_ids = [item.strip() for item in args.run_ids.split(",") if item.strip()]
        if len(run_ids) != len(lrs):
            raise ValueError("--run-ids must match --lrs length when provided.")
    else:
        run_ids = [f"rl_run_{i + 1:02d}" for i in range(len(lrs))]
    return [
        RunSpec(run_id=run_id, learning_rate=lr, seed=seed)
        for run_id, lr, seed in zip(run_ids, lrs, seeds, strict=True)
    ]


def _build_run_command(
    *,
    args: argparse.Namespace,
    spec: RunSpec,
    runs_root: Path,
) -> list[str]:
    log_dir = runs_root / spec.run_id
    cmd = [
        args.python,
        "-m",
        "rl.train_rl",
        "--run-id",
        spec.run_id,
        "--log-dir",
        str(log_dir),
        "--learning-rate",
        f"{spec.learning_rate:.6g}",
        "--seed",
        str(spec.seed),
        "--num-steps",
        str(args.num_steps),
        "--group-size",
        str(args.group_size),
    ]
    if args.sft_ckpt_path:
        cmd.extend(["--sft-ckpt-path", args.sft_ckpt_path])
    cmd.extend(spec.extra_args)
    return cmd


def _run_one(
    *,
    cmd: list[str],
    spec: RunSpec,
    runs_root: Path,
    dry_run: bool,
) -> dict[str, Any]:
    log_dir = _ensure_dir(runs_root / spec.run_id)
    stdout_path = log_dir / "stdout.log"
    stderr_path = log_dir / "stderr.log"
    started_at = datetime.now(timezone.utc).isoformat()
    logger.info("[%s] launching: %s", spec.run_id, shlex.join(cmd))
    if dry_run:
        return {
            "run_id": spec.run_id,
            "learning_rate": spec.learning_rate,
            "seed": spec.seed,
            "command": cmd,
            "started_at": started_at,
            "ended_at": None,
            "exit_code": None,
            "log_dir": str(log_dir),
            "metrics_path": str(log_dir / "metrics.jsonl"),
            "summary_path": str(log_dir / "summary.md"),
            "dry_run": True,
        }

    start_time = time.time()
    with stdout_path.open("w", encoding="utf-8") as out_handle, stderr_path.open(
        "w", encoding="utf-8"
    ) as err_handle:
        process = subprocess.Popen(
            cmd,
            cwd=str(PACKAGE_DIR),
            stdout=out_handle,
            stderr=err_handle,
            env=os.environ.copy(),
        )
        exit_code = process.wait()
    elapsed = time.time() - start_time
    ended_at = datetime.now(timezone.utc).isoformat()
    logger.info(
        "[%s] finished exit=%s elapsed=%.1fs", spec.run_id, exit_code, elapsed
    )
    return {
        "run_id": spec.run_id,
        "learning_rate": spec.learning_rate,
        "seed": spec.seed,
        "command": cmd,
        "started_at": started_at,
        "ended_at": ended_at,
        "exit_code": int(exit_code),
        "elapsed_s": round(elapsed, 1),
        "log_dir": str(log_dir),
        "metrics_path": str(log_dir / "metrics.jsonl"),
        "summary_path": str(log_dir / "summary.md"),
        "dry_run": False,
    }


def _collect_metric_curves(
    runs: list[dict[str, Any]],
) -> dict[str, dict[str, list[float]]]:
    curves: dict[str, dict[str, list[float]]] = {}
    for run in runs:
        metrics_path = Path(run["metrics_path"])
        if not metrics_path.exists():
            continue
        train_steps: list[float] = []
        train_rewards: list[float] = []
        train_losses: list[float] = []
        eval_steps: list[float] = []
        eval_rewards: list[float] = []
        with metrics_path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError:
                    continue
                phase = payload.get("phase")
                step = payload.get("step")
                if step is None:
                    continue
                if phase == "train":
                    train_steps.append(float(step))
                    train_rewards.append(float(payload.get("mean_episode_return", 0.0)))
                    if payload.get("loss") is not None:
                        train_losses.append(float(payload["loss"]))
                    else:
                        train_losses.append(float("nan"))
                elif phase == "eval":
                    eval_steps.append(float(step))
                    eval_rewards.append(float(payload.get("mean_episode_return", 0.0)))
        curves[run["run_id"]] = {
            "train_steps": train_steps,
            "train_rewards": train_rewards,
            "train_losses": train_losses,
            "eval_steps": eval_steps,
            "eval_rewards": eval_rewards,
        }
    return curves


def _plot_compare(
    runs_root: Path, curves: dict[str, dict[str, list[float]]]
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - matplotlib optional
        logger.warning("matplotlib not installed; skipping side-by-side plot.")
        return

    plots = [
        ("runs_reward_compare.png", "train_steps", "train_rewards", "Mean episode return (train)"),
        ("runs_loss_compare.png", "train_steps", "train_losses", "Importance-sampling loss"),
        ("runs_eval_compare.png", "eval_steps", "eval_rewards", "Mean episode return (eval)"),
    ]
    for filename, x_key, y_key, title in plots:
        fig, ax = plt.subplots(figsize=(10, 6))
        plotted = 0
        for run_id, data in curves.items():
            xs = data.get(x_key) or []
            ys = data.get(y_key) or []
            if not xs:
                continue
            ax.plot(xs, ys, marker="o", linewidth=1.5, label=run_id)
            plotted += 1
        if not plotted:
            plt.close(fig)
            continue
        ax.set_xlabel("RL step")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend()
        fig.tight_layout()
        fig.savefig(runs_root / filename, dpi=150)
        plt.close(fig)


def _write_summary(
    runs_root: Path,
    args: argparse.Namespace,
    runs: list[dict[str, Any]],
    curves: dict[str, dict[str, list[float]]],
) -> None:
    summary_path = runs_root / "runs_summary.md"
    csv_path = runs_root / "runs_summary.csv"

    rows: list[dict[str, Any]] = []
    for run in runs:
        run_curves = curves.get(run["run_id"], {})
        train_rewards = run_curves.get("train_rewards") or []
        eval_rewards = run_curves.get("eval_rewards") or []
        train_losses = [v for v in (run_curves.get("train_losses") or []) if not _is_nan(v)]
        rows.append(
            {
                **run,
                "best_train_return": max(train_rewards) if train_rewards else float("nan"),
                "final_train_return": train_rewards[-1] if train_rewards else float("nan"),
                "best_eval_return": max(eval_rewards) if eval_rewards else float("nan"),
                "final_eval_return": eval_rewards[-1] if eval_rewards else float("nan"),
                "min_train_loss": min(train_losses) if train_losses else float("nan"),
            }
        )

    with summary_path.open("w", encoding="utf-8") as handle:
        handle.write(f"# RL Runs Summary ({datetime.now(timezone.utc).isoformat()})\n\n")
        if args.sft_ckpt_path:
            handle.write(f"- SFT warm-start checkpoint: `{args.sft_ckpt_path}`\n")
        handle.write(f"- Runs root: `{runs_root}`\n")
        handle.write(f"- Steps per run: `{args.num_steps}`\n")
        handle.write(f"- Group size: `{args.group_size}`\n")
        handle.write(
            "\n| Run ID | LR | Seed | Exit | Elapsed (s) | Best Train | Final Train | "
            "Best Eval | Final Eval | Min Loss |\n"
        )
        handle.write("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n")
        for row in rows:
            handle.write(
                f"| {row['run_id']} | {row['learning_rate']:.4g} | {row['seed']} | "
                f"{row.get('exit_code', '-') } | {row.get('elapsed_s', '-') } | "
                f"{_fmt(row['best_train_return'])} | {_fmt(row['final_train_return'])} | "
                f"{_fmt(row['best_eval_return'])} | {_fmt(row['final_eval_return'])} | "
                f"{_fmt(row['min_train_loss'])} |\n"
            )
        handle.write("\n## Artifacts per run\n\n")
        for row in rows:
            handle.write(f"- `{row['run_id']}`: `{row['log_dir']}`\n")
        handle.write("\n")
        handle.write(
            "## Side-by-side curves\n\n"
            "- `runs_reward_compare.png`\n"
            "- `runs_loss_compare.png`\n"
            "- `runs_eval_compare.png`\n"
        )

    with csv_path.open("w", encoding="utf-8") as handle:
        handle.write(
            "run_id,learning_rate,seed,exit_code,elapsed_s,"
            "best_train_return,final_train_return,best_eval_return,final_eval_return,min_train_loss,log_dir\n"
        )
        for row in rows:
            handle.write(
                f"{row['run_id']},{row['learning_rate']},{row['seed']},"
                f"{row.get('exit_code', '')},{row.get('elapsed_s', '')},"
                f"{_csv(row['best_train_return'])},{_csv(row['final_train_return'])},"
                f"{_csv(row['best_eval_return'])},{_csv(row['final_eval_return'])},"
                f"{_csv(row['min_train_loss'])},"
                f"{row['log_dir']}\n"
            )

    runs_jsonl = runs_root / "runs.jsonl"
    with runs_jsonl.open("w", encoding="utf-8") as handle:
        for run in runs:
            payload = dict(run)
            payload["command"] = list(payload.get("command", []))
            handle.write(json.dumps(payload, default=_json_default) + "\n")


def _is_nan(value: float) -> bool:
    return value != value  # noqa: PLR0124 - explicit NaN check


def _fmt(value: float) -> str:
    if _is_nan(value):
        return "-"
    return f"{value:.4f}"


def _csv(value: float) -> str:
    if _is_nan(value):
        return ""
    return f"{value:.6f}"


def _json_default(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return dataclasses.asdict(value)
    return str(value)


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    runs = _resolve_runs(args)
    runs_root = _ensure_dir(Path(args.runs_root).expanduser())

    commands: list[tuple[RunSpec, list[str]]] = [
        (spec, _build_run_command(args=args, spec=spec, runs_root=runs_root))
        for spec in runs
    ]
    if args.dry_run:
        for spec, cmd in commands:
            print(f"# {spec.run_id} (lr={spec.learning_rate}, seed={spec.seed})")
            print(shlex.join(cmd))
        return 0

    results: list[dict[str, Any]] = []
    if args.parallel:
        max_workers = max(1, int(args.max_parallel))
        logger.info("Running %d runs in parallel (max=%d).", len(commands), max_workers)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {
                pool.submit(
                    _run_one,
                    cmd=cmd,
                    spec=spec,
                    runs_root=runs_root,
                    dry_run=False,
                ): spec
                for spec, cmd in commands
            }
            for future in as_completed(futures):
                results.append(future.result())
    else:
        logger.info("Running %d runs sequentially.", len(commands))
        for spec, cmd in commands:
            results.append(
                _run_one(cmd=cmd, spec=spec, runs_root=runs_root, dry_run=False)
            )

    results.sort(key=lambda r: r["run_id"])
    curves = _collect_metric_curves(results)
    _plot_compare(runs_root, curves)
    _write_summary(runs_root, args, results, curves)

    failed = [r for r in results if r.get("exit_code") not in (0, None)]
    logger.info(
        "Launched %d runs (%d failed). Summary: %s",
        len(results),
        len(failed),
        runs_root / "runs_summary.md",
    )
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
