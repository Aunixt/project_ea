"""Guard against accidental pooling of unmatched maps or failed navigation times."""
import unittest

from experiments.cross_report import compare, ROOTS
from experiments.cross_suite import RUNS


class CrossDesignTests(unittest.TestCase):
    def test_report_and_protocol_cover_same_jobs(self):
        self.assertEqual(tuple(RUNS), ROOTS)

    def test_paired_time_requires_two_successes_and_shared_seed(self):
        def case(kind, seed, ok, seconds, rng=17):
            return dict(scene=kind, seed=str(seed), algorithm_seed=str(rng), success=str(ok),
                        sim_time_s=str(seconds), angular_rms=".3", continuous_gap_m=".25",
                        path_length_m="22")

        a = [case("random", 1, 1, 25), case("random", 2, 0, 120),
             case("narrow", 1, 1, 16), case("random", 3, 1, 40)]
        b = [case("narrow", 1, 0, 120), case("random", 1, 1, 28),
             case("random", 2, 1, 37), case("random", 3, 1, 21, 31)]
        result = compare(a, b)
        self.assertEqual((result["matched"], result["both_ok"]), (3, 1))
        self.assertEqual(result["delta_sim_time_s"], -3)
        self.assertEqual((result["left_only"], result["right_only"]), (1, 1))
        self.assertEqual(result["faster"], 1)
