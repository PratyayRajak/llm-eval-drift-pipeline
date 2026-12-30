import unittest
from pipelines.drift_monitor import diagnose


class Drift(unittest.TestCase):
    def alerts(self, latest, *history):
        return diagnose({"m": latest}, [{"m": x} for x in history], {"m": .75})

    def test_missing(self):
        self.assertTrue(self.alerts(None))
        self.assertTrue(self.alerts(float("nan")))
        self.assertTrue(self.alerts(.8, None, .9))
        self.assertFalse(self.alerts(.8, None))

    def test_window(self):
        self.assertFalse(self.alerts(.8, .85))
        self.assertTrue(self.alerts(.8, .851))
        self.assertFalse(self.alerts(.8, .84, .84, .84, .84, .84, 1.0))

    def test_first_run(self):
        self.assertTrue(self.alerts(.7))
        self.assertFalse(self.alerts(.75))
