import unittest
import numpy as np

from audit import compare, jumps, takeover_coverage, DATA


class DiagnosticsTest(unittest.TestCase):
    def test_padding_and_separate_channels(self):
        y = np.zeros((1, 3, 7))
        pred = y.copy()
        pred[0, 1, :] = 2
        pred[0, 2, :] = np.nan
        out = compare(y, [[True, True, False]], [0], y, pred, prefix=1)
        self.assertEqual(out["prefix"]["arm_rmse_rad"]["b"], 0)
        self.assertAlmostEqual(out["full"]["arm_rmse_rad"]["b"], np.sqrt(2))
        self.assertEqual(out["full"]["gripper_mae_raw"]["b"], 1)
        self.assertIsNone(out["full"]["arm_rmse_rad"]["ci95"])

    def test_matched_resampling(self):
        y = np.zeros((3, 1, 7))
        a = y.copy()
        a[-1] = 3
        out = compare(y, np.ones((3, 1), bool), [0, 0, 1], a, a, prefix=1)
        self.assertEqual(out["prefix"]["episodes"], 2)
        self.assertEqual(out["prefix"]["arm_rmse_rad"]["ci95"], [0., 0.])

    def test_invalid_data(self):
        y = np.zeros((1, 1, 7))
        for mask in (True, False):
            with self.assertRaises(ValueError):
                compare(y, [[mask]], [1], y, y + np.nan, prefix=1)

    def test_replan(self):
        u = np.zeros((4, 7))
        u[:, 0] = [0, 1, 5, 6]
        u[:, 6] = [0, 99, 0, 99]
        out = jumps(u, [0, 0, 1, 1])
        self.assertEqual(out["replan"]["median_rad"], 4)
        self.assertEqual(out["within"]["median_rad"], 1)
        self.assertIsNone(jumps(u, [0]*4)["replan"]["p95_rad"])

    def test_takeover(self):
        out = takeover_coverage([[-1, 3], [], [4], [0, 0]])
        self.assertEqual(out, dict(takeovers=4, covered=2, missed_rows=[1, 2]))

    def test_release_windows(self):
        with np.load(DATA / "sim_windows.npz", allow_pickle=False) as d:
            val = d["split"] == "validation"
            fields = ("truth", "valid", "episode", "before", "uniform_channels_after")
            out = compare(*(d[k][val] for k in fields))
            self.assertEqual(out["prefix"]["episodes"], 8)
            self.assertEqual(out["full"]["valid_steps"], 3296)
            self.assertAlmostEqual(out["prefix"]["arm_rmse_rad"]["b"], .027540413)

    def test_applied_history(self):
        for path in DATA.glob("*.npz"):
            if path.name == "sim_windows.npz":
                continue
            with np.load(path, allow_pickle=False) as d:
                np.testing.assert_allclose(d["state"][::4], d["current"][:-1], atol=1e-6)
                self.assertEqual(jumps(d["applied"], d["plan_id"])["replan"]["n"], 561)


if __name__ == "__main__":
    unittest.main()
