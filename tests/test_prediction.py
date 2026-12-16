import unittest
from unittest.mock import Mock, patch

model, preprocessor = Mock(), Mock()
with patch("joblib.load", side_effect=lambda path: (
    preprocessor if path.name == "used_car_preprocessor.pkl" else model
)):
    import app


class PredictionTests(unittest.TestCase):
    def setUp(self):
        model.reset_mock()
        preprocessor.reset_mock()
        self.client = app.app.test_client()
        self.car = dict(brand="Maruti", year="2018", km_driven="45000",
                        mileage=20, engine=1197, max_power=82, torque=113,
                        seats=5, owner="First Owner", seller_type="Individual",
                        fuel="Petrol", transmission="Manual")

    def test_prediction(self):
        model.predict.return_value = [345678.126]
        response = self.client.post("/predict", json=self.car)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json["success"])
        self.assertEqual(response.json["price"], 345678.13)
        self.assertEqual(response.json["car_age"], 8)
        frame = preprocessor.transform.call_args.args[0]
        self.assertEqual(frame.loc[0, "year"], 2018)
        self.assertEqual(frame.loc[0, "car_age"], 8)
        self.assertEqual(frame.loc[0, "km_driven"], 45000.0)
        model.predict.assert_called_once_with(preprocessor.transform.return_value)

    def check_invalid(self):
        response = self.client.post("/predict", json=self.car)
        self.assertEqual(response.status_code, 400)
        self.assertFalse(response.json["success"])
        self.assertTrue(response.json["error"])
        model.predict.assert_not_called()

    def test_missing_brand(self):
        del self.car["brand"]
        self.check_invalid()

    def test_invalid_year(self):
        self.car["year"] = "unknown"
        self.check_invalid()
