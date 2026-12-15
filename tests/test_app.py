import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from app import app, form_to_features, height_to_centimeters


class PredictionInputTests(unittest.TestCase):
    def test_height_is_converted_from_feet_and_inches(self):
        self.assertAlmostEqual(height_to_centimeters("56"), 167.64)
        self.assertAlmostEqual(height_to_centimeters("510"), 177.8)

    def test_height_rejects_invalid_inches(self):
        with self.assertRaises(ValueError):
            height_to_centimeters("512")

    def test_form_values_follow_model_feature_order(self):
        features = form_to_features(
            {
                "height": "56",
                "weight": "150",
                "age": "20",
                "sex": "0",
                "team": "4",
                "season": "1",
            }
        )

        self.assertEqual(features[:2], [0.0, 20.0])
        self.assertAlmostEqual(features[2], 167.64)
        self.assertAlmostEqual(features[3], 150 / 2.205)
        self.assertEqual(features[4:], [4.0, 1.0])


class PredictionRouteTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_home_page_renders(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"What Sport Was Your Body Meant To Play?", response.content)

    def test_prediction_uses_parsed_form_features(self):
        model = Mock()
        model.predict.return_value = [1]
        form_data = {
            "height": "56",
            "weight": "150",
            "age": "20",
            "sex": "0",
            "team": "4",
            "season": "1",
        }

        with patch("app.get_model", return_value=model):
            response = self.client.post("/predict", data=form_data)

        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Your Body Was Meant For Judo", response.content)
        model.predict.assert_called_once()
        model_features = model.predict.call_args.args[0][0]
        self.assertEqual(model_features[:2], [0.0, 20.0])
        self.assertAlmostEqual(model_features[2], 167.64)

    def test_invalid_input_is_shown_on_the_form(self):
        response = self.client.post("/predict", data={"height": "512"})

        self.assertEqual(response.status_code, 400)
        self.assertIn(b"inches must be less than 12", response.content)


if __name__ == "__main__":
    unittest.main()
