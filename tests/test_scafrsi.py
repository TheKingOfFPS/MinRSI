import unittest

from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parents[1]/"scafrsi"))
from cycle import select_winner
from greedy_core import protocol
from select_data import choose, family


def records(start, count):
    return [{"question": {"problem_family_id": str(i)}, "target": f"target {i}"}
            for i in range(start, start + count)]


class ActionQuotaTests(unittest.TestCase):
    def setUp(self):
        self.pools = {
            "SELF": records(0, 2000), "BOUNDARY": records(0, 1999),
            "REF": records(2000, 2000), "REPLAY": records(500, 2000),
        }

    def test_config(self):
        self.assertEqual(protocol()["training"]["optimizer_calls"],63)
        self.assertEqual(protocol()["fresh_draws_per_family"],2)

    def test_policy_tie(self):
        self.assertEqual(select_winner({"ref_failure":200,"self_boundary":201,"self_uniform":201}), "self_uniform")
        self.assertEqual(select_winner({"ref_failure":202,"self_uniform":201}), "ref_failure")
        with self.assertRaises(ValueError): select_winner({})

    def test_partial_action_supply(self):
        for action in ("self_uniform", "ref_failure"):
            selected, _ = choose(self.pools, 1, action)
            self.assertEqual(len(selected), 2000)
        selected, evidence = choose(self.pools, 1, "self_boundary")
        self.assertEqual(selected, [])
        self.assertEqual(evidence["BOUNDARY"], {"available": 1999, "required": 2000})

    def test_mixed_excludes_overlapping_history(self):
        for number, replay in ((1, 0), (2, 500), (8, 500)):
            selected, _ = choose(self.pools, number, "mixed_replay")
            self.assertEqual(len(set(map(family, selected))), 2000)
            self.assertEqual(sum(row["replay"] for row in selected), replay)
            self.assertEqual(selected, choose(self.pools, number, "mixed_replay")[0])


if __name__ == "__main__":
    unittest.main()
