"""Checks that the saved data and model files agree with each other."""
import unittest
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"


class TestPipelineOutputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schedule = pd.read_csv(PROCESSED / "IPL_2026_Schedule.csv")
        cls.predictions = pd.read_csv(PROCESSED / "predictions_2026.csv")
        cls.teams = set(joblib.load(MODELS / "preprocess" / "team_categories.pkl"))

    def test_every_scheduled_match_has_one_prediction(self):
        self.assertEqual(
            sorted(self.schedule["Match No"]), sorted(self.predictions["Match No"])
        )

    def test_predicted_winner_is_playing(self):
        p = self.predictions
        playing = (p["Predicted Winner"] == p["Home Team"]) | (
            p["Predicted Winner"] == p["Away Team"]
        )
        self.assertTrue(playing.all(), p[~playing])

    def test_winner_probability_is_between_50_and_100(self):
        self.assertTrue(self.predictions["Win Probability %"].between(50, 100).all())

    def test_model_knows_every_scheduled_team(self):
        scheduled = set(self.schedule["Home Team"]) | set(self.schedule["Away Team"])
        self.assertEqual(scheduled - self.teams, set())

    def test_old_team_names_map_to_current_names(self):
        mapping = joblib.load(MODELS / "mappings" / "team_name_mapping.pkl")
        self.assertEqual(mapping["Delhi Daredevils"], "Delhi Capitals")
        self.assertEqual(mapping["Kings XI Punjab"], "Punjab Kings")


if __name__ == "__main__":
    unittest.main()
