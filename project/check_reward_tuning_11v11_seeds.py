"""Run the five-opponent 11v11 reward batch across reproducible match seeds."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

from project.reward_tuning_11v11 import parse_candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    seed_options = parser.add_mutually_exclusive_group()
    seed_options.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    seed_options.add_argument("--seed", type=int, help="run only one match seed")
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--minutes", type=float, default=45.)
    duration.add_argument("--steps", type=int)
    parser.add_argument("--model-seed", type=int, default=0)
    parser.add_argument("--home-policy", choices=("actor", "rule"), default="actor")
    parser.add_argument("--batch-mode", choices=("vectorized", "bounded"), default="vectorized")
    parser.add_argument("--reward-config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds = args.seeds if args.seed is None else [args.seed]
    if len(set(seeds)) != len(seeds):
        parser.error("--seeds must be unique")
    if args.steps is not None and args.steps <= 0:
        parser.error("--steps must be positive")
    if args.steps is None and (not math.isfinite(args.minutes) or args.minutes <= 0):
        parser.error("--minutes must be finite and positive")
    try:
        raw = args.reward_config.read_bytes() if args.reward_config is not None else None
        _, tuning = parse_candidates(raw)
    except (OSError, ValueError, TypeError, OverflowError) as error:
        parser.error(f"--reward-config: {error}")

    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    duration_flag = ["--minutes", str(args.minutes)] if args.steps is None else ["--steps", str(args.steps)]
    options = [*duration_flag, "--model-seed", str(args.model_seed), "--batch-mode", args.batch_mode]
    options.extend(["--home-policy", args.home_policy])
    if raw is not None:
        snapshot = output / "reward_config.json"
        snapshot.write_bytes(raw)
        options.extend(["--reward-config", str(snapshot)])

    report = {
        "diagnostic_only": True, "status": "running", "seeds": seeds,
        "completed_seeds": [], "minutes_as_control_steps": args.minutes if args.steps is None else None,
        "step_override": args.steps, "model_seed": args.model_seed if args.home_policy == "actor" else None,
        "batch_mode": args.batch_mode, "home_policy": args.home_policy,
        "reward_tuning": tuning, "matches": [],
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }

    def save():
        temp = output / "summary.tmp"
        temp.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        temp.replace(output / "summary.json")

    save()
    for index, seed in enumerate(seeds, start=1):
        match_dir = output / f"seed_{seed}"
        print(f"Seed {index}/{len(seeds)}: {seed}", flush=True)
        try:
            subprocess.run([
                sys.executable, "-u", "-m", "project.check_reward_tuning_11v11_batch",
                *options, "--seed", str(seed), "--output", str(match_dir),
            ], check=True)
            result = json.loads((match_dir / "summary.json").read_text())
            if result["status"] != "complete":
                raise RuntimeError(f"incomplete match batch for seed {seed}")
        except (subprocess.CalledProcessError, OSError, ValueError, KeyError, RuntimeError):
            report.update(status="failed", failed_seed=seed)
            save()
            raise
        report["matches"].extend({"seed": seed, **match} for match in result["matches"])
        report["completed_seeds"].append(seed)
        save()
    report["status"] = "complete"
    save()
    print(f"Results: {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
