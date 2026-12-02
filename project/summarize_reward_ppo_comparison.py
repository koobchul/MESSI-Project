"""Summarize completed evaluation-only PPO matches by actor and seed."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    matches = []
    for path in sorted(args.run.glob("seed_*/summary.json")):
        summary = json.loads(path.read_text())
        for actor, arm in summary["arms"].items():
            matches.extend((actor, match) for match in arm["evaluation"])
    if not matches:
        parser.exit(1, "No completed evaluation matches yet.\n")
    print(f"{'Actor':<18} {'Seed':>4} {'Score':>7} {'Pass':>5} {'Shot':>5} {'Tackle':>6} {'Reward':>9}")
    for actor, match in sorted(matches, key=lambda item: (item[0], item[1]["seed"])):
        score = "-".join(map(str, match["score"]))
        print(f"{actor:<18} {match['seed']:>4} {score:>7} {match['completed_passes']:>5} "
              f"{match['rewarded_shots']:>5} {match['tackles']:>6} {match['reward_total']:>9.3f}")


if __name__ == "__main__":
    main()
