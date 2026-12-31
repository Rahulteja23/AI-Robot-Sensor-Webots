"""Offline regression tests for the simulator and its action evaluation."""

import json
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import headless_validation as sim  # noqa: E402
import mission_holdout as benchmark  # noqa: E402


class NavigationTests(unittest.TestCase):
    def test_replay_by_mission_id(self):
        for seed in (101, 103, 301, 304):
            first = sim.ms.random_mission(seed)
            repeat = sim.ms.mission_from_id(str(seed))
            self.assertEqual(first["seed"], seed)
            self.assertEqual(first["start"], repeat["start"])
            self.assertEqual(first["goal"], repeat["goal"])
            self.assertEqual(
                [leg["path"] for leg in first["legs"]],
                [leg["path"] for leg in repeat["legs"]],
            )

    def test_routes_connect_to_lifts_and_respect_robot_radius(self):
        for seed in (*benchmark.TRAIN, *benchmark.TEST):
            with self.subTest(seed=seed):
                mission = sim.ms.random_mission(seed)
                legs = mission["legs"]
                self.assertEqual(
                    len(legs), 1 if mission["floor_s"] == mission["floor_g"] else 2
                )
                self.assertEqual(legs[0]["start"], mission["start"])
                self.assertEqual(legs[-1]["end"], mission["goal"])
                self.assertIsNone(legs[-1]["lift"])
                if len(legs) == 2:
                    self.assertEqual(legs[0]["end"], legs[0]["lift"].pad)
                    self.assertEqual(legs[0]["end"], legs[1]["start"])
                    self.assertEqual(legs[0]["lift_to"], legs[1]["floor"])
                for leg in legs:
                    self.assertLess(math.dist(leg["path"][0], leg["start"]), 1e-8)
                    self.assertLess(math.dist(leg["path"][-1], leg["end"]), 1e-8)
                    for x, y in leg["path"]:
                        self.assertGreaterEqual(
                            sim.hp.static_clearance(leg["floor"], x, y),
                            sim.sc.ROBOT_RADIUS,
                        )

    def test_offline_cross_floor_mission(self):
        result = sim.run_trial(103, random_mission=True, use_ml=True)
        self.assertEqual(result["result"], "success")
        self.assertEqual(result["collisions"], 0)
        self.assertEqual(result["rides"], 1)
        self.assertGreater(result["min_clear"], 0)
        self.assertTrue(result["brain"].ml._y)


class HoldoutTests(unittest.TestCase):
    def test_train_test_overlap_fails_before_simulation(self):
        with (
            patch.object(benchmark, "TEST", (benchmark.TRAIN[0],)),
            patch.object(benchmark, "collect") as collect,
        ):
            with self.assertRaisesRegex(ValueError, "disjoint"):
                benchmark.main()
            collect.assert_not_called()

    def test_stop_absent_is_different_from_missing_every_stop(self):
        no_stop = benchmark.score(np.array(["RIGHT"]), np.array(["STOP"]))
        missed = benchmark.score(np.array(["STOP"]), np.array(["RIGHT"]))
        self.assertIsNone(no_stop["stop_recall"])
        self.assertEqual(missed["stop_recall"], 0.0)

    def test_reference_scores_follow_from_counts(self):
        report = json.loads(benchmark.OUT.read_text(encoding="utf-8"))
        self.assertEqual([r["seed"] for r in report["train"]], list(benchmark.TRAIN))
        self.assertEqual([r["seed"] for r in report["test"]], list(benchmark.TEST))
        support = sum(r["samples"] for r in report["test"])
        stops = sum(r["stop"] for r in report["test"])
        for name, metrics in report["models"].items():
            with self.subTest(model=name):
                labels = np.asarray(metrics["labels"])
                table = np.asarray(metrics["confusion_matrix"])
                self.assertEqual(table.sum(), support)
                self.assertEqual(table[metrics["labels"].index("STOP")].sum(), stops)
                row, col = np.indices(table.shape).reshape(2, -1)
                actual = np.repeat(labels[row], table.ravel())
                predicted = np.repeat(labels[col], table.ravel())
                scores = benchmark.score(actual, predicted)
                for metric in ("accuracy", "macro_f1", "stop_recall"):
                    self.assertAlmostEqual(metrics[metric], scores[metric])
