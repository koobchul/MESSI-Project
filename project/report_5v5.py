"""Export paired 5v5 training scores and available player observations."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean


MATCH_FIELDS = ("reward", "seed", "set", "match", "opponent", "match_seed", "goals_for", "goals_against",
                "win", "paired", "summary")
PLAYER_FIELDS = (*MATCH_FIELDS, "slot", "player_id", "team", "role", "pass_releases", "shot_releases",
                 "tackles_won", "catches", "open_play_carrier_frames", "passes_to_teammate_in_legacy_log",
                 "legacy_policy_catches", "player_source")
SET_FIELDS = ("reward", "set", "matches", "seeds", "win_rate_percent", "goals_for_per_match",
              "goals_against_per_match")
COMMON_SETTINGS = ("players_per_team", "formation_5v5", "opponent_order", "opponent_plans",
                   "sets_per_seed", "chunk_steps_per_match", "max_steps_per_match", "control_dt_seconds",
                   "declared_fulltime_seconds", "hidden_widths", "baseline_weights", "goalkeeper_weights",
                   "gamma", "target_kl", "source_sha256", "runner_sha256")


def read(path):
    return json.loads(path.read_text())


def collect(root, reward, historical):
    paths = sorted(root.glob("seed_*/summary.json")) or [root / "summary.json"]
    specs, scores, players = {}, {}, {}
    for path in paths:
        report = read(path)
        if historical and reward == "baseline" and "field_reward" not in report:
            first = read(path.parent / report["matches"][0]["path"] / "summary.json")
            if (first.get("field_weights") and "fine_grained_weights" not in first
                    and first.get("formation") == [[-50, 0], [-30, -15], [-30, 15], [-10, -8], [-10, 8]]):
                report.update(field_reward="baseline", formation_5v5="2-2")
        if report.get("players_per_team") != 5 or report.get("field_reward") != reward:
            raise ValueError(f"Expected 5v5 {reward} training results in {path}")
        if report.get("mode") == "evaluation" or report.get("max_steps_per_match") is not None:
            raise ValueError(f"Expected full-duration training in {path}")
        seed = report["seed"] if "seed" in report else report["initialization_seed"]
        if seed in specs:
            raise ValueError(f"Duplicate initialization seed {seed} in {root}")
        specs[seed] = {key: report[key] for key in COMMON_SETTINGS if key in report}
        if "runtime" in report:
            specs[seed]["runtime"] = {
                key: value for key, value in report["runtime"].items()
                if key not in ("device_count", "device_kinds")
            }
        for match in report["matches"]:
            if not match.get("full_match_finished"):
                continue
            match_seed = match["seed"] if "seed" in match else match["match_seed"]
            key = (seed, match["set"], match["match_number"], match["opponent"], match_seed)
            goals_for, goals_against = match["score"]
            if key in scores:
                raise ValueError(f"Duplicate match {key} in {path}")
            scores[key] = dict(zip(MATCH_FIELDS, (reward, *key, goals_for, goals_against,
                                                  int(goals_for > goals_against), False, str(path)), strict=True))
            players[key] = player_rows(path.parent, match)
    return specs, scores, players


def player_rows(seed_dir, match):
    if "player_stats" in match:
        return [{**player, "player_source": "transition_receipts"} for player in match["player_stats"]]
    if "path" not in match:
        return []
    match_dir = seed_dir / match["path"]
    source = match_dir / "field_pass_kicks.jsonl"
    if not source.is_file():
        return []
    match_report = read(match_dir / "summary.json")
    releases = Counter()
    completions = Counter()
    with source.open() as stream:
        for line in stream:
            event = json.loads(line)
            player_id = event["passer_player_id"]
            releases[player_id] += 1
            completions[player_id] += event["outcome"] == "teammate"
    roles = ("GK", "DEF", "DEF", "FWD", "FWD") if match_report.get("formation_5v5", "2-2") == "2-2" else (
        "GK", "DEF", "DEF", "MID", "FWD"
    )
    rows = []
    for slot in match_report["role_slots"]["field"]:
        player_id = match_report["roster_ids"][slot]
        rows.append({"slot": slot, "player_id": player_id, "team": 0, "role": roles[slot],
                     "pass_releases": releases[player_id], "passes_to_teammate_in_legacy_log": completions[player_id],
                     "player_source": str(source)})
    for slot in match_report["role_slots"]["gk"]:
        rows.append({"slot": slot, "player_id": match_report["roster_ids"][slot], "team": 0, "role": "GK",
                     "legacy_policy_catches": match_report["gk_catches"],
                     "player_source": str(match_dir / "summary.json")})
    return rows


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def plot(path, rows, paired, unpaired, historical):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained")
    series = (("win_rate_percent", "Win rate (%)"), ("goals_for_per_match", "Goals scored / match"),
              ("goals_against_per_match", "Goals conceded / match"))
    for ax, (metric, label) in zip(axes, series, strict=True):
        for reward, style in (("baseline", "o-"), ("fine-grained", "s--")):
            group = [row for row in rows if row["reward"] == reward]
            ax.plot([r["set"] for r in group], [r[metric] for r in group], style,
                    label=reward if group else "_nolegend_", markerfacecolor="none")
        ax.set(xlabel="Training set (5 opponents scheduled per seed)", ylabel=label,
               xticks=sorted({row["set"] for row in rows}))
        ax.grid(alpha=0.25)
    axes[0].set_ylim(-3, 103)
    if rows:
        axes[-1].legend()
    title = "Historical 5v5 scores (different source revisions)" if historical else "5v5 training results"
    fig.suptitle(f"{title} | {paired} paired fixtures | {unpaired} unmatched results excluded")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--fine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical", action="store_true", help="allow historical serial reports with differing revisions")
    args = parser.parse_args()
    baseline, fine = (collect(root, reward, args.historical) for root, reward in
                      ((args.baseline, "baseline"), (args.fine, "fine-grained")))
    for seed in baseline[0].keys() & fine[0].keys():
        left, right = baseline[0][seed], fine[0][seed]
        differences = {k for k in left.keys() | right.keys() if left.get(k) != right.get(k)}
        if args.historical:
            differences -= {"runner_sha256", "source_sha256"}
        if differences:
            parser.error(f"seed {seed} uses different settings: {', '.join(sorted(differences))}")
    paired = baseline[1].keys() & fine[1].keys()
    scores, players, series = [], [], []
    for _, matches, match_players in (baseline, fine):
        groups = defaultdict(list)
        for key, row in sorted(matches.items()):
            row["paired"] = key in paired
            scores.append(row)
            players.extend({**row, **player} for player in match_players[key])
            if row["paired"]:
                groups[row["set"]].append(row)
        for set_number, group in groups.items():
            series.append({
                "reward": group[0]["reward"], "set": set_number, "matches": len(group),
                "seeds": len({r["seed"] for r in group}),
                "win_rate_percent": 100 * mean(r["win"] for r in group),
                "goals_for_per_match": mean(r["goals_for"] for r in group),
                "goals_against_per_match": mean(r["goals_against"] for r in group),
            })
    args.output.mkdir(parents=True, exist_ok=False)
    write_csv(args.output / "matches.csv", MATCH_FIELDS, scores)
    write_csv(args.output / "players.csv", PLAYER_FIELDS, players)
    write_csv(args.output / "sets.csv", SET_FIELDS, series)
    plot(args.output / "learning_curves.png", series, len(paired), len(scores) - 2 * len(paired), args.historical)
    info = {
        "baseline_source": str(args.baseline), "fine_source": str(args.fine),
        "baseline_settings_by_seed": baseline[0], "fine_settings_by_seed": fine[0],
        "historical_mode": args.historical,
        "paired_fixtures": len(paired), "unmatched_results": len(scores) - 2 * len(paired),
        "match_score_rows": len(scores), "player_rows": len(players),
        "chart_scope": "Fulltime training fixtures paired by initialization seed, set, match number, opponent and match seed",
        "missing_player_metrics": "Blank cells represent unavailable metrics",
    }
    (args.output / "report.json").write_text(json.dumps(info, indent=2) + "\n")
    print(f"{args.output}: {len(scores)} match results, {len(paired)} pairs, {len(players)} player rows")


if __name__ == "__main__":
    main()
