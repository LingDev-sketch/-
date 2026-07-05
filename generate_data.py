from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT = DATA_DIR / "used_car_transactions.xlsx"


def make_data(n: int = 3000, seed: int = 20260705) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    brands = ["NIO", "Tesla", "BYD", "BMW", "Audi", "Mercedes", "XPeng", "Li Auto"]
    brand_probs = [0.16, 0.14, 0.18, 0.12, 0.10, 0.10, 0.10, 0.10]
    brand_base_price = {
        "NIO": 360000,
        "Tesla": 300000,
        "BYD": 180000,
        "BMW": 420000,
        "Audi": 380000,
        "Mercedes": 450000,
        "XPeng": 240000,
        "Li Auto": 340000,
    }
    brand_residual_bonus = {
        "NIO": 0.04,
        "Tesla": 0.05,
        "BYD": 0.02,
        "BMW": 0.03,
        "Audi": 0.01,
        "Mercedes": 0.04,
        "XPeng": 0.00,
        "Li Auto": 0.03,
    }

    cities = ["上海", "北京", "深圳", "杭州", "成都", "武汉", "南京", "苏州"]
    energy_map = {
        "NIO": "纯电",
        "Tesla": "纯电",
        "BYD": "新能源",
        "BMW": "燃油",
        "Audi": "燃油",
        "Mercedes": "燃油",
        "XPeng": "纯电",
        "Li Auto": "增程",
    }

    brand = rng.choice(brands, size=n, p=brand_probs)
    age_years = rng.choice(np.arange(1, 8), size=n, p=[0.15, 0.22, 0.20, 0.17, 0.12, 0.08, 0.06])
    mileage_km = np.maximum(3000, rng.normal(age_years * 18000, 9000, n)).astype(int)
    city = rng.choice(cities, size=n)
    energy_type = np.array([energy_map[b] for b in brand])
    accident_count = rng.choice([0, 1, 2], size=n, p=[0.82, 0.15, 0.03])
    maintenance_count = np.maximum(0, (age_years * rng.normal(1.8, 0.45, n)).round()).astype(int)
    owner_count = rng.choice([1, 2, 3], size=n, p=[0.72, 0.23, 0.05])
    config_level = rng.choice(["低配", "中配", "高配"], size=n, p=[0.25, 0.50, 0.25])
    battery_health = np.where(
        np.isin(energy_type, ["纯电", "新能源", "增程"]),
        np.clip(rng.normal(95 - age_years * 2.2 - mileage_km / 50000, 3.5, n), 70, 100),
        np.nan,
    )

    original_price = np.array([brand_base_price[b] for b in brand]) * rng.normal(1.0, 0.09, n)
    config_bonus = pd.Series(config_level).map({"低配": -0.04, "中配": 0.0, "高配": 0.06}).to_numpy()
    city_bonus = pd.Series(city).map({"上海": 0.03, "北京": 0.02, "深圳": 0.025, "杭州": 0.015, "成都": 0.0, "武汉": -0.01, "南京": 0.005, "苏州": 0.01}).to_numpy()
    energy_bonus = pd.Series(energy_type).map({"纯电": 0.02, "新能源": 0.01, "增程": 0.025, "燃油": 0.0}).to_numpy()

    residual_rate = (
        0.88
        - age_years * 0.075
        - mileage_km / 100000 * 0.08
        - accident_count * 0.09
        - (owner_count - 1) * 0.035
        + np.array([brand_residual_bonus[b] for b in brand])
        + config_bonus
        + city_bonus
        + energy_bonus
        + np.nan_to_num((battery_health - 88) * 0.003)
        + rng.normal(0, 0.035, n)
    )
    residual_rate = np.clip(residual_rate, 0.18, 0.92)
    transaction_price = original_price * residual_rate

    df = pd.DataFrame(
        {
            "car_id": [f"CAR{i:05d}" for i in range(1, n + 1)],
            "brand": brand,
            "series": [f"{b}-{rng.choice(['A', 'B', 'C'])}" for b in brand],
            "city": city,
            "energy_type": energy_type,
            "age_years": age_years,
            "mileage_km": mileage_km,
            "accident_count": accident_count,
            "maintenance_count": maintenance_count,
            "owner_count": owner_count,
            "config_level": config_level,
            "battery_health": np.round(battery_health, 1),
            "original_price": np.round(original_price, 0).astype(int),
            "transaction_price": np.round(transaction_price, 0).astype(int),
            "residual_rate": np.round(residual_rate, 4),
        }
    )
    return df


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = make_data()
    with pd.ExcelWriter(OUTPUT, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="used_cars", index=False)
    print(OUTPUT)


if __name__ == "__main__":
    main()
