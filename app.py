from flask import Flask, render_template, request
import joblib
import pandas as pd
from pathlib import Path

app = Flask(__name__)
ROOT = Path(__file__).parent
car_model = joblib.load(ROOT / "models" / "car_price_model.joblib")
house_model = joblib.load(ROOT / "models" / "house_price_model.joblib")

def money(value):
    return f"{value:,.0f}".replace(",", " ")

@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    kind = request.form.get("kind", "car")
    if request.method == "POST":
        try:
            if kind == "car":
                data = {
                    "year": int(request.form["year"]),
                    "mileage": float(request.form["mileage"]),
                    "engine": float(request.form["engine"]),
                    "horsepower": float(request.form["horsepower"]),
                    "fuel": request.form["fuel"],
                    "transmission": request.form["transmission"],
                    "brand": request.form["brand"],
                }
                prediction = car_model.predict(pd.DataFrame([data]))[0]
                result = {"label": "Avtomobil taxminiy narxi", "value": money(max(0, prediction)), "unit": "USD"}
            else:
                data = {
                    "rooms": int(request.form["rooms"]),
                    "area": float(request.form["area"]),
                    "floor": int(request.form["floor"]),
                    "total_floors": int(request.form["total_floors"]),
                    "district": request.form["district"],
                    "condition": request.form["condition"],
                    "building_type": request.form["building_type"],
                }
                prediction = house_model.predict(pd.DataFrame([data]))[0]
                result = {"label": "Kvartira taxminiy narxi", "value": money(max(0, prediction)), "unit": "USD"}
        except (ValueError, KeyError) as exc:
            error = "Ma’lumotlarni tekshiring. Barcha maydonlarni to‘g‘ri to‘ldiring."
    return render_template("index.html", result=result, error=error, kind=kind)

if __name__ == "__main__":
    app.run(debug=True)
