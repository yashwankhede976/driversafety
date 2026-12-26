import unittest

import evaluate_eyes as ev


def perfect_samples(lag):
    """Samples that follow the cues exactly, delayed by `lag` seconds."""
    samples = []
    t = 0.0
    while t < ev.DURATION:
        samples.append((t, ev.truth_at(t, lag)))
        t += 0.1
    return samples


class EvaluationTests(unittest.TestCase):
    def test_truth_follows_cues(self):
        self.assertEqual(ev.truth_at(1, 0), "open")
        self.assertEqual(ev.truth_at(6, 0), "closed")
        self.assertEqual(ev.truth_at(11, 0), "open")

    def test_truth_is_delayed_by_lag(self):
        self.assertEqual(ev.truth_at(5.5, 1.0), "open")
        self.assertEqual(ev.truth_at(6.5, 1.0), "closed")

    def test_perfect_samples_score_100_percent(self):
        samples = perfect_samples(1.5)
        self.assertEqual(ev.score(samples, 1.5)["accuracy"], 1.0)

    def test_best_lag_recovers_the_true_delay(self):
        lag, result = ev.best_lag(perfect_samples(1.5))
        self.assertAlmostEqual(lag, 1.5, places=1)
        self.assertGreater(result["accuracy"], 0.99)

    def test_always_open_detector_misses_every_closed_sample(self):
        samples = [(t, "open") for t in (6.0, 7.0, 8.0, 16.0, 17.0)]
        result = ev.score(samples, 0.0)
        self.assertEqual(result["closed_hit"], 0)
        self.assertEqual(result["closed_total"], 5)

    def test_timeline_reports_share_of_closed_frames_per_second(self):
        samples = [(6.0, "closed"), (6.5, "open"), (7.0, "closed"), (7.5, "closed")]
        text = ev.timeline(samples)
        self.assertIn("6s", text)
        self.assertIn("50%", text)
        self.assertIn("100%", text)


if __name__ == "__main__":
    unittest.main()
