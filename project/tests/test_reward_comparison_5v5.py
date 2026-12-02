import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from project import run_reward_comparison_5v5 as comparison


class RewardComparisonTests(unittest.TestCase):
    def test_all_conditions_use_matched_evaluation_and_publish(self):
        training_conditions = []
        current_condition = None
        evaluation_count = 0

        def metrics(condition, *, evaluate=False):
            bonus_count = 2 if condition == "fine-grained" else 1
            terms = {"pass": {"nonzero_frames": bonus_count}}
            if evaluate or condition == "fine-grained":
                terms.update({key: {"nonzero_frames": bonus_count} for key in ("forward_pass_bonus", "interception_bonus")})
            return {"score": [1, 0], "terminated": False,
                    "field_activity": {"shot_releases": 1, "open_play_field_possession_frames": 30},
                    "field_pass_kicks": {"releases_by_restart": {"open_play": 2},
                                         "outcomes_by_restart": {"open_play": {"teammate": 1}}},
                    "reward_terms": {"field": terms}}

        def train(output, seed, max_steps, *, sets_per_seed, players_per_team, field_reward, formation_5v5):
            nonlocal current_condition
            self.assertEqual((max_steps, players_per_team), (None, 5))
            self.assertIn(formation_5v5, ("2-2", "2-1-1"))
            current_condition = field_reward
            training_conditions.append((field_reward, seed))
            first = output / "first"
            first.mkdir(parents=True)
            comparison.save_report(first, dict.fromkeys((
                "declared_fulltime_seconds", "control_dt_seconds", "roster_ids", "formation",
                "actor_learning_rate", "critic_learning_rate", "chunk_steps", "gamma", "target_kl",
                "field_weights", "goalkeeper_weights", "source_sha256",
            ), 1))
            comparison.save_report(output, {"matches": [
                {"path": "first", "steps": 64, "cumulative_training_steps": 64 * (idx + 1), "opponent": plan,
                 "match_seed": seed + 3 * idx, "match_number": idx + 1,
                 "checkpoint": f"match_{idx + 1:02d}/checkpoint_final.pkl", "full_match_finished": True,
                 **metrics(field_reward)}
                for idx, plan in enumerate(comparison.OPPONENT_PLANS * sets_per_seed)
            ]})
            return output / "checkpoint_final.pkl"

        def evaluate(command, *, check):
            nonlocal evaluation_count
            evaluation_count += 1
            self.assertTrue(check)
            self.assertIn("--evaluate-checkpoint", command)
            self.assertNotIn("--max-steps", command)
            self.assertEqual(command[command.index("--field-reward") + 1], "fine-grained")
            self.assertEqual(command[command.index("--formation-5v5") + 1], "2-1-1")
            output = Path(command[command.index("--output") + 1])
            output.mkdir(parents=True)
            comparison.save_report(output, {
                "status": "complete", "mode": "evaluation", "full_match_finished": True,
                "checkpoint_field_reward": current_condition, "updates": {"field": 0, "gk": 0},
                **metrics(current_condition, evaluate=True),
            })

        with (TemporaryDirectory() as directory, patch.object(comparison, "train_series", train),
              patch.object(comparison.subprocess, "run", evaluate),
              patch.object(comparison, "initial_parameter_digest", return_value="matching-initial-state")):
            root = Path(directory) / "training_only"
            for task in range(6):
                comparison.run_task(root, task, sets_per_seed=2)
            self.assertEqual(evaluation_count, 0)
            self.assertFalse((root / "comparison/evaluation.csv").exists())
            report = comparison.read_summary(root / "comparison")
            self.assertEqual((report["training_matches"], report["evaluation_matches"]), (60, 0))
            self.assertEqual(len(report["training_by_seed"]), 6)
            with (root / "comparison/training.csv").open() as handle:
                training_rows = list(csv.DictReader(handle))
            baseline_rows = [row for row in training_rows if row["condition"] == "baseline"]
            self.assertEqual(len(baseline_rows), 30)
            self.assertTrue(all(row["completed_forward_passes"] == "" for row in baseline_rows))

            training_conditions.clear()
            root = Path(directory) / "with_evaluation"
            for task in range(6):
                comparison.run_task(root, task, evaluate=True, formation_5v5="2-1-1")
            self.assertEqual(training_conditions, [(c, s) for c in comparison.CONDITIONS for s in comparison.SEEDS])
            with (root / "comparison/evaluation.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 30)
            for seed in comparison.SEEDS:
                baseline, fine = ([row["seed"] for row in rows if row["training_seed"] == str(seed)
                                   and row["condition"] == condition] for condition in comparison.CONDITIONS)
                self.assertEqual(baseline, fine)
                self.assertTrue(all(int(value) >= 1000 for value in baseline))

            report = comparison.read_summary(root / "comparison")
            paired = report["statistics_across_seeds"]["fine_minus_baseline"]
            self.assertEqual(paired["completed_forward_passes"], {"n_seeds": 3, "mean": 1, "sample_sd": 0.})
            self.assertEqual(paired["field_pass_reception_rate"]["mean"], 0.)

            group = root / "fine-grained/seed_1"
            corrupted = comparison.read_summary(group)
            corrupted["initial_parameter_sha256"] = "different"
            comparison.save_report(group, corrupted)
            with self.assertRaisesRegex(ValueError, "unmatched initial_parameter_sha256"):
                comparison.summarize(root)


if __name__ == "__main__":
    unittest.main()
