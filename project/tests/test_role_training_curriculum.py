import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from project.train_fresh_role_series_11v11 import OPPONENT_PLANS, main, train_curriculum, train_series


class CurriculumTests(unittest.TestCase):
    def test_actor_handoff_and_same_size_continuation(self):
        calls = []

        def run_match(command, *, check):
            self.assertTrue(check)

            def arg(name):
                return command[command.index(name) + 1]

            output = Path(arg("--output"))
            output.mkdir(parents=True)
            final = output / "checkpoint_final.pkl"
            step = 64
            previous_steps = int(Path(arg("--continue-from")).read_text()) if "--continue-from" in command else 0
            cumulative = previous_steps + step
            final.write_text(str(cumulative))
            status = {
                "status": "complete", "steps": step, "cumulative_training_steps": cumulative,
                "full_match_finished": True, "terminated": False, "score": [0, 0], "updates": {},
                "gk_catches": 0, "reward_terms": {}, "previous_training_steps": previous_steps,
            }
            if arg("--players-per-team") == "5":
                status["formation_5v5"] = arg("--formation-5v5")
            if "--init-from-5v5" in command:
                steps = int(Path(arg("--init-from-5v5")).read_text())
                status.update(actor_pretraining_5v5_steps=steps, critic_pretraining_5v5_steps=steps)
            (output / "summary.json").write_text(json.dumps(status))
            calls.append((command, final, int(arg("--seed")), int(arg("--players-per-team")), arg("--opponent-plan")))

        with TemporaryDirectory() as directory, patch("project.train_fresh_role_series_11v11.subprocess.run", run_match):
            output = Path(directory) / "curriculum"
            train_curriculum(output, 1, None, 1, 1)
            count = len(OPPONENT_PLANS)
            self.assertEqual([call[2] for call in calls], list(range(1, 1 + 6 * count, 3)))
            self.assertEqual([call[3] for call in calls], [5] * count + [11] * count)
            self.assertEqual([call[4] for call in calls], list(OPPONENT_PLANS) * 2)
            self.assertIn("--fresh", calls[0][0])
            for index, (command, _, _, _, _) in enumerate(calls[1:], 1):
                index_of_flag = command.index("--init-from-5v5" if index == count else "--continue-from")
                self.assertEqual(Path(command[index_of_flag + 1]), calls[index - 1][1])

            report = json.loads((output / "summary.json").read_text())
            self.assertEqual(report["status"], "complete")
            self.assertEqual(output / report["transfer_checkpoint"], calls[count - 1][1])
            self.assertEqual(output / report["final_checkpoint"], calls[-1][1])
            full_team = json.loads((output / "11v11/summary.json").read_text())
            self.assertEqual(full_team["pretraining_5v5_steps"], count * 64)

            previous = calls[-1][1]
            train_series(Path(directory) / "resumed", 1, None, 1, resume=output / "11v11")
            resumed = calls[2 * count]
            self.assertEqual(resumed[2], 1 + 6 * count)
            self.assertEqual(Path(resumed[0][resumed[0].index("--continue-from") + 1]), previous)

            standalone = Path(directory) / "standalone_5v5"
            with patch("sys.argv", ["train", "--output", str(standalone), "--seed", "0", "--players-per-team", "5",
                                    "--formation-5v5", "2-1-1"]):
                main()
            report = json.loads((standalone / "summary.json").read_text())
            self.assertEqual(report["players_per_team"], 5)
            self.assertEqual(report["formation_5v5"], "2-1-1")
            self.assertEqual(report["scheduled_matches"], count)
            self.assertEqual(standalone / report["final_checkpoint"], calls[-1][1])
            with self.assertRaisesRegex(ValueError, "same team size"):
                train_series(Path(directory) / "wrong_size", 0, None, 1, resume=standalone)
            with self.assertRaisesRegex(ValueError, "same 5v5 formation"):
                train_series(Path(directory) / "wrong_formation", 0, None, 1, resume=standalone, players_per_team=5)
            previous = calls[-1][1]
            start = len(calls)
            train_series(Path(directory) / "resumed_5v5", 0, None, 1, resume=standalone, players_per_team=5,
                         formation_5v5="2-1-1")
            command, _, seed, team_size, _ = calls[start]
            self.assertEqual((seed, team_size), (3 * count, 5))
            self.assertEqual(Path(command[command.index("--continue-from") + 1]), previous)


if __name__ == "__main__":
    unittest.main()
