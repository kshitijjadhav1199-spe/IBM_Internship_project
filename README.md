# AutoPredict AI

Estimate a used car’s price in Indian rupees from its age, specifications and ownership history. The Flask app serves a browser form and a JSON endpoint. Both use the same saved preprocessor and tuned Random Forest regressor.

![AutoPredict AI vehicle inputs and valuation panel](docs/valuation.png)

## Run locally

Use a Python virtual environment. From a terminal, run

```sh
git clone https://github.com/kshitijjadhav1199-spe/IBM_Internship_project.git
cd IBM_Internship_project
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\activate.bat` in Windows Command Prompt. Then run

```sh
python -m pip install -r requirements.txt
python app.py
```

Open [the local form](http://127.0.0.1:5000/) and enter the vehicle details. Keep both trusted model files, `final_used_car_price_model.pkl` and `used_car_preprocessor.pkl`, beside `app.py`. The app loads them at startup. Use the debug server only for local development.

## Try a prediction

Send this example JSON to `POST /predict` with the header `Content-Type: application/json`.

```json
{
  "brand": "Maruti", "year": 2018, "km_driven": 45000,
  "mileage": 20, "engine": 1197, "max_power": 82,
  "torque": 113, "seats": 5, "owner": "First Owner",
  "seller_type": "Individual", "fuel": "Petrol", "transmission": "Manual"
}
```

A successful response includes `price` in rupees, `car_age`, `model`, `r2` and `success`. The app calculates age relative to **2026**, so a 2018 car has an age of 8 even if you run the app in a later year. A missing field or an unreadable year returns HTTP 400 with an error message.

## How to interpret the estimates

The project reports these results for the tuned Random Forest model. See [the notebooks](Notebooks/) for the training work.

| Metric | Reported value |
| --- | ---: |
| R² | 0.9330 |
| Mean absolute error | ₹70,906.35 |
| Root mean squared error | ₹121,236.86 |

The average absolute difference between estimated and observed prices was approximately ₹71,000 in the reported evaluation. Individual errors can be larger. Compare the estimate with recent local listings and the vehicle’s condition.

## Tests and contributions

From the project root, run `python -m unittest discover -s tests -v`. The tests replace the saved model and preprocessor with test doubles to check input conversion, age calculation, response formatting and error handling. They do not measure model accuracy.

For a bug report, include the input values, expected result and actual response. Leave out personal information. For changes to the prediction logic, include a test that demonstrates the change.
