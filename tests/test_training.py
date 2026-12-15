import importlib.util
import unittest
from pathlib import Path

import pandas as pd


TRAINING_SCRIPT = Path(__file__).resolve().parents[1] / "training files" / "train.py"
SPEC = importlib.util.spec_from_file_location("training_script", TRAINING_SCRIPT)
training_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(training_script)


class TrainingPreparationTests(unittest.TestCase):
    def test_category_encoding_preserves_first_seen_order(self):
        data = pd.DataFrame({"Sport": ["Swimming", "Judo", "Swimming"]})

        encoded = training_script.encode_categories(data, ["Sport"])

        self.assertEqual(encoded["Sport"].tolist(), [0.0, 1.0, 0.0])
        self.assertEqual(data["Sport"].tolist(), ["Swimming", "Judo", "Swimming"])

    def test_balancing_skips_classes_below_the_requested_count(self):
        data = pd.DataFrame(
            {
                "Sport": ["Swimming"] * 4 + ["Judo"] * 3,
                "Age": list(range(7)),
            }
        )

        balanced = training_script.balance_sports(data, samples_per_sport=4)

        self.assertEqual(len(balanced), 4)
        self.assertEqual(balanced["Sport"].unique().tolist(), ["Swimming"])
        self.assertEqual(
            balanced["Age"].tolist(),
            training_script.balance_sports(data, samples_per_sport=4)["Age"].tolist(),
        )


if __name__ == "__main__":
    unittest.main()
