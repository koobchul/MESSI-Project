"""Train through sets of five rule opponents, optionally starting with 5v5."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import subprocess
import sys


OPPONENT_PLANS = ("salida_lavolpiana", "juego_de_posicion", "gegenpress", "catenaccio", "zona_mista")
DEFAULT_SETS_PER_SEED = 6


def save_report(output, report):
    temporary = output / "summary.tmp"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(output / "summary.json")


def resume_state(source, seed, players_per_team, field_reward, formation_5v5, field_actor_mode="shared"):
    report = json.loads((source / "summary.json").read_text())
    matches = report["matches"]
    if (report["status"] != "complete" or report["initialization_seed"] != seed
            or report.get("players_per_team", 11) != players_per_team
            or report.get("max_steps_per_match") is not None or not matches
            or len(matches) != report["scheduled_matches"]
            or tuple(report["opponent_plans"]) != OPPONENT_PLANS):
        raise ValueError("--resume-series requires a completed full-length series with the same team size, seed and opponents")
    if report.get("field_reward", "baseline") != field_reward:
        raise ValueError("--resume-series requires the same field reward")
    if report.get("field_actor_mode", "shared") != field_actor_mode:
        raise ValueError("--resume-series requires the same field actor mode")
    if players_per_team == 5 and report.get("formation_5v5", "2-2") != formation_5v5:
        raise ValueError("--resume-series requires the same 5v5 formation")
    last = matches[-1]
    index = last["match_number"]
    if index % len(OPPONENT_PLANS) or last["opponent"] != OPPONENT_PLANS[-1]:
        raise ValueError("--resume-series must end at the end of an opponent set")
    checkpoint = source / last["checkpoint"]
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return checkpoint, index, last["cumulative_training_steps"], report.get("match_seed_offset", 0)


def train_series(output, seed, max_steps, sets_per_seed=DEFAULT_SETS_PER_SEED, resume=None, *,
                 players_per_team=11, init_from_5v5=None, seed_offset=0, field_reward="baseline",
                 formation_5v5="2-2", field_actor_mode="shared"):
    previous, start_index, previous_steps = None, 0, 0
    if resume is not None:
        previous, start_index, previous_steps, seed_offset = resume_state(resume, seed, players_per_team,
                                                                          field_reward, formation_5v5, field_actor_mode)
    output.mkdir(parents=True, exist_ok=False)
    schedule = OPPONENT_PLANS * sets_per_seed
    report = {
        "status": "running", "initialization_seed": seed, "opponent_plans": OPPONENT_PLANS,
        "sets_per_seed": sets_per_seed, "scheduled_matches": len(schedule),
        "prior_matches": start_index, "prior_training_steps": previous_steps,
        "resume_series": str(resume) if resume is not None else None,
        "players_per_team": players_per_team,
        "field_reward": field_reward,
        "field_actor_mode": field_actor_mode,
        "formation_11v11": "4-4-2" if players_per_team == 11 else None,
        "formation_5v5": formation_5v5 if players_per_team == 5 else None,
        "match_seed_offset": seed_offset,
        "init_from_5v5": str(init_from_5v5) if init_from_5v5 is not None else None,
        "max_steps_per_match": max_steps, "matches": [],
        "runner_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    save_report(output, report)
    pass_restarts = Counter()
    pass_outcomes = {}
    for index, opponent in enumerate(schedule, start_index):
        set_index, opponent_index = divmod(index, len(OPPONENT_PLANS))
        # Array seeds 0/1/2 use distinct match streams across the entire series.
        match_seed = seed + 3 * (index + seed_offset)
        match_dir = output / f"match_{index + 1:02d}_{opponent}"
        if previous is not None:
            options = ["--continue-from", str(previous)]
        elif init_from_5v5 is not None:
            options = ["--init-from-5v5", str(init_from_5v5)]
        else:
            options = ["--fresh"]
        if max_steps is not None:
            options.extend(["--max-steps", str(max_steps)])
        if players_per_team == 5:
            options.extend(["--formation-5v5", formation_5v5])
        if field_actor_mode == "position":
            options.extend(["--field-actor-mode", field_actor_mode])
        report["current_match"] = {
            "set": set_index + 1, "match_in_set": opponent_index + 1, "match_number": index + 1,
            "opponent": opponent, "match_seed": match_seed, "path": match_dir.name,
        }
        save_report(output, report)
        print(f"Set {set_index + 1}/{start_index // len(OPPONENT_PLANS) + sets_per_seed}, "
              f"match {index + 1}/{start_index + len(schedule)}: "
              f"{opponent}, seed={match_seed}", flush=True)
        try:
            subprocess.run([
                sys.executable, "-u", "-m", "project.run_role_reward_ppo_11v11",
                "--output", str(match_dir), "--seed", str(match_seed), "--opponent-plan", opponent,
                "--players-per-team", str(players_per_team), "--field-reward", field_reward,
                "--record-pass-kicks", *options,
            ], check=True)
            match = json.loads((match_dir / "summary.json").read_text())
            previous = match_dir / "checkpoint_final.pkl"
            if match["status"] != "complete" or not previous.is_file():
                raise RuntimeError(f"incomplete match artifacts in {match_dir}")
            if match.get("field_reward", "baseline") != field_reward:
                raise RuntimeError(f"unexpected field reward in {match_dir}")
            if match.get("field_actor_mode", "shared") != field_actor_mode:
                raise RuntimeError(f"unexpected field actor mode in {match_dir}")
            if players_per_team == 5 and match.get("formation_5v5", "2-2") != formation_5v5:
                raise RuntimeError(f"unexpected 5v5 formation in {match_dir}")
            if max_steps is None and not (match["full_match_finished"] or match["terminated"]):
                raise RuntimeError(f"native match did not finish in {match_dir}")
            expected = report["matches"][-1]["cumulative_training_steps"] if report["matches"] else previous_steps
            if match["previous_training_steps"] != expected:
                raise RuntimeError(f"checkpoint step lineage differs in {match_dir}")
            if init_from_5v5 is not None and index == 0:
                actor_steps = match.get("actor_pretraining_5v5_steps")
                critic_steps = match.get("critic_pretraining_5v5_steps")
                if not actor_steps or actor_steps != critic_steps:
                    raise RuntimeError(f"5v5 actor and critic transfer receipt differs in {match_dir}")
                report["pretraining_5v5_steps"] = actor_steps
        except (OSError, KeyError, ValueError, RuntimeError, subprocess.CalledProcessError):
            report["status"] = "failed"
            save_report(output, report)
            raise
        pass_summary = match.get("field_pass_kicks")
        if pass_summary is not None:
            pass_restarts.update(pass_summary["releases_by_restart"])
            for phase, outcomes in pass_summary["outcomes_by_restart"].items():
                pass_outcomes.setdefault(phase, Counter()).update(outcomes)
            report["field_pass_kicks"] = {
                "releases_by_restart": dict(pass_restarts),
                "outcomes_by_restart": {phase: dict(counts) for phase, counts in pass_outcomes.items()},
            }
        report["matches"].append({
            **report["current_match"], "steps": match["steps"],
            "cumulative_training_steps": match["cumulative_training_steps"],
            "score": match["score"], "full_match_finished": match["full_match_finished"],
            "terminated": match["terminated"], "updates": match["updates"],
            "reward_terms": match["reward_terms"], "gk_catches": match["gk_catches"],
            "field_activity": match.get("field_activity"),
            "field_pass_kicks": pass_summary,
            "checkpoint": str(previous.relative_to(output)),
        })
        save_report(output, report)
    report.pop("current_match")
    report["status"] = "complete"
    report["final_checkpoint"] = str(previous.relative_to(output))
    save_report(output, report)
    print(f"Series completed: {output / 'summary.json'}", flush=True)
    return previous


def train_curriculum(output, seed, max_steps, pretraining_sets, full_team_sets, *, field_reward="baseline",
                     formation_5v5="2-2", field_actor_mode="shared"):
    output.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "seed": seed, "field_reward": field_reward, "active_stage": "5v5", "stages": {
        "5v5": "5v5/summary.json", "11v11": "11v11/summary.json",
    }}
    save_report(output, report)
    try:
        pretraining_matches = pretraining_sets * len(OPPONENT_PLANS)
        first_checkpoint = train_series(output / "5v5", seed, max_steps, pretraining_sets,
                                        players_per_team=5, field_reward=field_reward, formation_5v5=formation_5v5,
                                        field_actor_mode=field_actor_mode)
        report.update(active_stage="11v11", transfer_checkpoint=str(first_checkpoint.relative_to(output)))
        save_report(output, report)
        final = train_series(output / "11v11", seed, max_steps, full_team_sets,
                             init_from_5v5=first_checkpoint, seed_offset=pretraining_matches, field_reward=field_reward,
                             field_actor_mode=field_actor_mode)
    except (OSError, KeyError, ValueError, RuntimeError, subprocess.CalledProcessError):
        report["status"] = "failed"
        save_report(output, report)
        raise
    report.pop("active_stage")
    report.update(status="complete", final_checkpoint=str(final.relative_to(output)))
    save_report(output, report)
    print(f"Curriculum completed: {output / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--players-per-team", type=int, choices=(5, 11), default=11,
                        help="team size for a standalone series")
    parser.add_argument("--field-reward", choices=("baseline", "fine-grained"), default="baseline")
    parser.add_argument("--field-actor-mode", choices=("shared", "position"), default="shared")
    parser.add_argument("--match-seed-offset", type=int, default=0, help="skip this many match seeds before the 11v11 series")
    parser.add_argument("--formation-5v5", choices=("2-2", "2-1-1"))
    parser.add_argument("--max-steps-per-match", type=int, help="short diagnostic limit for each match")
    parser.add_argument("--sets-per-seed", type=int,
                        help="number of complete five-opponent sets")
    parser.add_argument("--resume-series", type=Path, help="continue a completed seed directory in a new output")
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument("--curriculum", action="store_true", help="train 5v5, then train 11v11 in the same job")
    initialization.add_argument("--init-from-5v5", type=Path, help="start the 11v11 series from an existing 5v5 checkpoint")
    parser.add_argument("--pretraining-sets", type=int, help="number of five-match 5v5 sets, default 1")
    args = parser.parse_args()
    if args.sets_per_seed is None:
        args.sets_per_seed = 1 if args.resume_series is not None or args.players_per_team == 5 else DEFAULT_SETS_PER_SEED
    if args.seed < 0 or (args.max_steps_per_match is not None and args.max_steps_per_match <= 0):
        parser.error("seed must be nonnegative and a step limit must be positive")
    if args.sets_per_seed <= 0 or (args.pretraining_sets is not None and args.pretraining_sets <= 0):
        parser.error("sets must be positive")
    if args.match_seed_offset < 0 or (args.match_seed_offset and (args.curriculum or args.resume_series)):
        parser.error("--match-seed-offset must be nonnegative and is for standalone series")
    if args.pretraining_sets is not None and not args.curriculum:
        parser.error("--pretraining-sets requires --curriculum")
    if args.resume_series is not None and (args.curriculum or args.init_from_5v5 is not None):
        parser.error("--resume-series cannot be combined with --curriculum or --init-from-5v5")
    if args.players_per_team == 5 and (args.curriculum or args.init_from_5v5 is not None):
        parser.error("--players-per-team 5 starts a standalone 5v5 series")
    if args.formation_5v5 and args.players_per_team != 5 and not args.curriculum:
        parser.error("--formation-5v5 requires 5v5 training")
    if args.field_actor_mode == "position" and (args.players_per_team == 5 or args.curriculum):
        if args.formation_5v5 != "2-1-1":
            parser.error("position actors in 5v5 require --formation-5v5 2-1-1")
    if args.init_from_5v5 is not None and not args.init_from_5v5.is_file():
        parser.error("--init-from-5v5 must point to an existing file")
    if args.curriculum:
        train_curriculum(args.output.resolve(), args.seed, args.max_steps_per_match,
                         args.pretraining_sets or 1, args.sets_per_seed, field_reward=args.field_reward,
                         formation_5v5=args.formation_5v5 or "2-2", field_actor_mode=args.field_actor_mode)
        return
    resume = args.resume_series.resolve() if args.resume_series is not None else None
    source = args.init_from_5v5.resolve() if args.init_from_5v5 is not None else None
    train_series(args.output.resolve(), args.seed, args.max_steps_per_match, args.sets_per_seed, resume,
                 players_per_team=args.players_per_team, init_from_5v5=source, field_reward=args.field_reward,
                 formation_5v5=args.formation_5v5 or "2-2", field_actor_mode=args.field_actor_mode,
                 seed_offset=args.match_seed_offset)


if __name__ == "__main__":
    main()
