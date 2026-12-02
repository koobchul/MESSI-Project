"""Run or summarize the paired baseline and fine-grained 5v5 experiment."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import pickle
import statistics
import subprocess
import sys

from project import train_fresh_role_series_11v11 as series

from project.train_fresh_role_series_11v11 import OPPONENT_PLANS, save_report, train_series


CONDITIONS = ("baseline", "fine-grained")
SEEDS = (0, 1, 2)
EVALUATION_SEED_START = 1000


def read_summary(directory):
    return json.loads((directory / "summary.json").read_text())


def initial_parameter_digest(path):
    import jax
    import numpy as np

    with path.open("rb") as handle:
        state = pickle.load(handle)
    digest = hashlib.sha256()
    for key in ("actor_params", "critic_params", "actor_opt_state", "critic_opt_state"):
        leaves, tree = jax.tree.flatten(state[key])
        digest.update(str(tree).encode())
        for leaf in leaves:
            array = np.asarray(leaf)
            digest.update(repr((array.dtype.str, array.shape)).encode())
            digest.update(array.tobytes())
    return digest.hexdigest()


def match_metrics(match):
    field = match["field_activity"]
    passes = match["field_pass_kicks"]
    rewards = match["reward_terms"]["field"]
    goals_for, goals_against = match["score"]
    return {
        "goals_for": goals_for, "goals_against": goals_against,
        "wins": int(goals_for > goals_against), "draws": int(goals_for == goals_against),
        "early_terminations": int(match["terminated"]),
        "shots": field["shot_releases"], "possession_frames": field["open_play_field_possession_frames"],
        "open_play_field_pass_kicks": passes["releases_by_restart"].get("open_play", 0),
        "open_play_field_passes_to_teammate": passes["outcomes_by_restart"].get("open_play", {}).get("teammate", 0),
        "baseline_completed_passes": rewards["pass"]["nonzero_frames"],
        "completed_forward_passes": rewards.get("forward_pass_bonus", {}).get("nonzero_frames"),
        "controlled_interceptions": rewards.get("interception_bonus", {}).get("nonzero_frames"),
    }


def run_task(root, task, *, sets_per_seed=1, evaluate=False, formation_5v5="2-2"):
    condition_index, seed_index = divmod(task, len(SEEDS))
    condition, seed = CONDITIONS[condition_index], SEEDS[seed_index]
    output = root / condition / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "condition": condition, "seed": seed, "sets_per_seed": sets_per_seed,
              "formation_5v5": formation_5v5, "evaluation_enabled": evaluate, "evaluation": []}
    save_report(output, report)
    try:
        train_dir = output / "training"
        checkpoint = train_series(train_dir, seed, None, sets_per_seed=sets_per_seed,
                                  players_per_team=5, field_reward=condition, formation_5v5=formation_5v5)
        training = read_summary(train_dir)
        first_dir = train_dir / training["matches"][0]["path"]
        first = read_summary(first_dir)
        report.update(training_steps=training["matches"][-1]["cumulative_training_steps"],
                      training_full_matches=sum(match["full_match_finished"] for match in training["matches"]),
                      training_matches=[[match["opponent"], match["match_seed"]] for match in training["matches"]],
                      initial_parameter_sha256=initial_parameter_digest(first_dir / "checkpoint_initial.pkl"),
                      final_checkpoint=str(checkpoint.relative_to(output)),
                      comparison_config={key: first[key] for key in (
                          "declared_fulltime_seconds", "control_dt_seconds", "roster_ids", "formation",
                          "actor_learning_rate", "critic_learning_rate", "chunk_steps", "gamma", "target_kl",
                          "field_weights", "goalkeeper_weights", "source_sha256",
                      )})
        report["comparison_config"]["experiment_source_sha256"] = {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in (Path(__file__), Path(series.__file__))
        }
        report["training"] = [
            {"match_number": match["match_number"], "opponent": match["opponent"], "seed": match["match_seed"],
             "steps": match["steps"], "checkpoint": str(Path("training") / match["checkpoint"]), **match_metrics(match)}
            for match in training["matches"]
        ]
        save_report(output, report)
        evaluation_seed_start = max(EVALUATION_SEED_START, len(SEEDS) * len(OPPONENT_PLANS) * sets_per_seed)
        for index, opponent in enumerate(OPPONENT_PLANS if evaluate else ()):
            match_seed = evaluation_seed_start + len(SEEDS) * index + seed
            match_dir = output / "evaluation" / f"match_{index + 1:02d}_{opponent}"
            # Use one scoring configuration for both fixed policies. No PPO takes place in evaluation.
            subprocess.run([
                sys.executable, "-u", "-m", "project.run_role_reward_ppo_11v11", "--players-per-team", "5",
                "--formation-5v5", formation_5v5,
                "--field-reward", "fine-grained", "--evaluate-checkpoint", str(checkpoint), "--record-pass-kicks",
                "--seed", str(match_seed), "--opponent-plan", opponent, "--output", str(match_dir),
            ], check=True)
            match = read_summary(match_dir)
            if (match["status"] != "complete" or match["mode"] != "evaluation"
                    or not (match["full_match_finished"] or match["terminated"])
                    or match["checkpoint_field_reward"] != condition or any(match["updates"].values())):
                raise RuntimeError(f"invalid evaluation in {match_dir}")
            report["evaluation"].append({"opponent": opponent, "seed": match_seed,
                                         "summary": str((match_dir / "summary.json").relative_to(output)),
                                         **match_metrics(match)})
            save_report(output, report)
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.CalledProcessError) as error:
        report.update(status="failed", error=str(error))
        save_report(output, report)
        raise
    report["status"] = "complete"
    save_report(output, report)
    try:
        complete = all(read_summary(root / group / f"seed_{index}")["status"] == "complete"
                       for group in CONDITIONS for index in SEEDS)
    except FileNotFoundError:
        complete = False
    if complete:
        # Shared directory creation elects one array task to publish the aggregate.
        try:
            (root / "comparison").mkdir()
        except FileExistsError:
            return
        summarize(root)


def summarize(root):
    train_rows, evaluation_rows, training_by_seed = [], [], []
    paired = []
    evaluation_enabled = None
    for seed in SEEDS:
        baseline, fine = (read_summary(root / condition / f"seed_{seed}") for condition in CONDITIONS)
        for condition, trial in zip(CONDITIONS, (baseline, fine), strict=True):
            if evaluation_enabled is None:
                evaluation_enabled = trial["evaluation_enabled"]
            if (trial["status"] != "complete" or trial["condition"] != condition or trial["seed"] != seed
                    or trial["evaluation_enabled"] != evaluation_enabled
                    or tuple(row["opponent"] for row in trial["training"]) != OPPONENT_PLANS * trial["sets_per_seed"]
                    or tuple(row["opponent"] for row in trial["evaluation"]) != (OPPONENT_PLANS if evaluation_enabled else ())):
                raise ValueError(f"incomplete or mismatched {condition} seed {seed}")
            train_rows.extend({"condition": condition, "training_seed": seed, **match} for match in trial["training"])
            training_by_seed.append({"condition": condition, "seed": seed, "steps": trial["training_steps"],
                                     "final_checkpoint": str(Path(condition) / f"seed_{seed}" / trial["final_checkpoint"])})
        for key in ("formation_5v5", "initial_parameter_sha256", "training_matches", "comparison_config"):
            if baseline[key] != fine[key]:
                raise ValueError(f"seed {seed} has unmatched {key}")
        if not evaluation_enabled:
            continue
        seed_results = []
        for trial in (baseline, fine):
            matches = trial["evaluation"]
            evaluation_rows.extend({"condition": trial["condition"], "training_seed": seed, **match} for match in matches)
            names = [key for key in matches[0] if key not in ("opponent", "seed", "summary")]
            means = {key: statistics.mean(match[key] for match in matches) for key in names}
            total_kicks = sum(match["open_play_field_pass_kicks"] for match in matches)
            total_received = sum(match["open_play_field_passes_to_teammate"] for match in matches)
            means["field_pass_reception_rate"] = total_received / total_kicks if total_kicks else None
            seed_results.append(means)
        if [m["seed"] for m in baseline["evaluation"]] != [m["seed"] for m in fine["evaluation"]]:
            raise ValueError(f"seed {seed} has unmatched evaluation seeds")
        delta = {key: seed_results[1][key] - value if value is not None and seed_results[1][key] is not None else None
                 for key, value in seed_results[0].items()}
        paired.append({"seed": seed, "baseline": seed_results[0], "fine-grained": seed_results[1],
                       "fine_minus_baseline": delta,
                       "training_steps": {trial["condition"]: trial["training_steps"] for trial in (baseline, fine)}})
    statistics_by_group = {}
    for group in (*CONDITIONS, "fine_minus_baseline") if paired else ():
        statistics_by_group[group] = {}
        for key in paired[0][group]:
            values = [pair[group][key] for pair in paired if pair[group][key] is not None]
            statistics_by_group[group][key] = {
                "n_seeds": len(values), "mean": statistics.mean(values) if values else None,
                "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
            }
    output = root / "comparison"
    output.mkdir(exist_ok=True)
    for name, rows in (("training", train_rows), ("evaluation", evaluation_rows)):
        if rows:
            temporary = output / f"{name}.tmp"
            with temporary.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(output / f"{name}.csv")
    summary = {"status": "complete", "training_matches": len(train_rows), "training_by_seed": training_by_seed,
               "evaluation_matches": len(evaluation_rows)}
    if paired:
        summary.update(per_seed=paired, statistics_across_seeds=statistics_by_group)
    save_report(output, summary)
    print(f"Comparison: {output / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--task", type=int, choices=range(len(CONDITIONS) * len(SEEDS)))
    mode.add_argument("--summarize", action="store_true")
    parser.add_argument("--sets-per-seed", type=int, default=1, help="sets of five training matches")
    parser.add_argument("--formation-5v5", choices=("2-2", "2-1-1"), default="2-2")
    parser.add_argument("--evaluate", action="store_true", help="evaluate the final model after training")
    args = parser.parse_args()
    if args.sets_per_seed < 1:
        parser.error("--sets-per-seed must be positive")
    if args.summarize:
        summarize(args.output.resolve())
    else:
        run_task(args.output.resolve(), args.task, sets_per_seed=args.sets_per_seed, evaluate=args.evaluate,
                 formation_5v5=args.formation_5v5)


if __name__ == "__main__":
    main()
