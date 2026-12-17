"""Create demo training data and train two regression models.
Synthetic data is used so the project runs immediately without downloading a dataset.
For real-world use, replace the generated data with verified market listings.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
import joblib

ROOT = Path(__file__).parent
MODEL_DIR = ROOT / "models"
MODEL_DIR.mkdir(exist_ok=True)
rng = np.random.default_rng(42)

# Car dataset (synthetic USD prices)
n = 2500
brands = ["Chevrolet", "Toyota", "Kia", "Hyundai", "BMW", "Mercedes", "Lexus"]
fuels = ["Benzin", "Gaz", "Dizel", "Gibrid", "Elektr"]
transmissions = ["Avtomat", "Mexanika"]
brand_factor = {"Chevrolet": 0.85, "Toyota": 1.15, "Kia": 0.95, "Hyundai": 0.98, "BMW": 1.45, "Mercedes": 1.5, "Lexus": 1.4}
car = pd.DataFrame({
    "year": rng.integers(2000, 2027, n),
    "mileage": rng.integers(0, 350000, n),
    "engine": rng.choice([1.2, 1.5, 1.6, 2.0, 2.4, 3.0, 4.0], n),
    "horsepower": rng.integers(70, 450, n),
    "fuel": rng.choice(fuels, n),
    "transmission": rng.choice(transmissions, n),
    "brand": rng.choice(brands, n),
})
age = 2026 - car.year
car_price = (4500 + (car.year - 2000)*520 + car.horsepower*22 + car.engine*650
             - car.mileage*0.018 + car.brand.map(brand_factor)*6500
             + (car.transmission == "Avtomat")*900 + (car.fuel == "Gibrid")*1600
             + rng.normal(0, 2800, n))
car["price"] = np.clip(car_price, 1200, 100000)
car.to_csv(ROOT / "data" / "sample_cars.csv", index=False) if (ROOT/"data").exists() else None

car_features = ["year", "mileage", "engine", "horsepower", "fuel", "transmission", "brand"]
car_pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["fuel","transmission","brand"])], remainder="passthrough")
car_pipe = Pipeline([("prep", car_pre), ("model", RandomForestRegressor(n_estimators=160, random_state=42, min_samples_leaf=2))])
car_pipe.fit(car[car_features], car["price"])
joblib.dump(car_pipe, MODEL_DIR / "car_price_model.joblib")

# Apartment dataset (synthetic USD prices)
n = 3000
districts = ["Chilonzor", "Yunusobod", "Mirzo Ulug‘bek", "Yakkasaroy", "Sergeli", "Olmazor", "Uchtepa"]
district_factor = {"Chilonzor": 1.05, "Yunusobod": 1.18, "Mirzo Ulug‘bek": 1.22, "Yakkasaroy": 1.4, "Sergeli": 0.88, "Olmazor": 0.93, "Uchtepa": 0.9}
conditions = ["Yangi", "Yaxshi", "Ta’mirtalab"]
building_types = ["Yangi qurilish", "Panel", "G‘isht"]
house = pd.DataFrame({
    "rooms": rng.integers(1, 6, n),
    "area": rng.integers(25, 220, n),
    "floor": rng.integers(1, 17, n),
    "total_floors": rng.choice([5, 9, 12, 16], n),
    "district": rng.choice(districts, n),
    "condition": rng.choice(conditions, n),
    "building_type": rng.choice(building_types, n),
})
house["floor"] = np.minimum(house["floor"], house["total_floors"])
condition_bonus = house.condition.map({"Yangi": 1.12, "Yaxshi": 1.0, "Ta’mirtalab": 0.82})
type_bonus = house.building_type.map({"Yangi qurilish": 1.15, "Panel": 0.9, "G‘isht": 1.05})
house_price = (house.area*850*house.district.map(district_factor)*condition_bonus*type_bonus
               + house.rooms*1500 + rng.normal(0, 6500, n))
house["price"] = np.clip(house_price, 18000, 350000)
house.to_csv(ROOT / "data" / "sample_apartments.csv", index=False) if (ROOT/"data").exists() else None

house_features = ["rooms", "area", "floor", "total_floors", "district", "condition", "building_type"]
house_pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), ["district","condition","building_type"])], remainder="passthrough")
house_pipe = Pipeline([("prep", house_pre), ("model", RandomForestRegressor(n_estimators=160, random_state=42, min_samples_leaf=2))])
house_pipe.fit(house[house_features], house["price"])
joblib.dump(house_pipe, MODEL_DIR / "house_price_model.joblib")
print("Models trained and saved in models/")
