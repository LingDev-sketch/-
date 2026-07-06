from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT = DATA_DIR / "used_car_transactions.xlsx"


def make_data(n: int = 3600, seed: int = 20260706) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    brands = ["NIO", "Tesla", "BYD", "BMW", "Audi", "Mercedes", "XPeng", "Li Auto"]
    brand_probs = [0.22, 0.14, 0.16, 0.10, 0.09, 0.09, 0.10, 0.10]
    brand_base_price = {
        "NIO": 365000,
        "Tesla": 300000,
        "BYD": 185000,
        "BMW": 420000,
        "Audi": 380000,
        "Mercedes": 455000,
        "XPeng": 245000,
        "Li Auto": 345000,
    }
    brand_residual_bonus = {
        "NIO": 0.045,
        "Tesla": 0.050,
        "BYD": 0.020,
        "BMW": 0.025,
        "Audi": 0.015,
        "Mercedes": 0.035,
        "XPeng": 0.005,
        "Li Auto": 0.030,
    }
    nio_series = ["ES6", "EC6", "ET5", "ET7", "ES8"]
    other_series = ["A", "B", "C"]
    cities = ["上海", "北京", "深圳", "杭州", "成都", "武汉", "南京", "苏州", "广州"]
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
    age_years = rng.choice(np.arange(1, 9), size=n, p=[0.13, 0.20, 0.20, 0.16, 0.12, 0.09, 0.06, 0.04])
    mileage_km = np.maximum(3000, rng.normal(age_years * 17500, 9500, n)).astype(int)
    city = rng.choice(cities, size=n)
    energy_type = np.array([energy_map[b] for b in brand])
    accident_count = rng.choice([0, 1, 2, 3], size=n, p=[0.80, 0.15, 0.04, 0.01])
    maintenance_count = np.maximum(0, (age_years * rng.normal(1.9, 0.45, n)).round()).astype(int)
    owner_count = rng.choice([1, 2, 3, 4], size=n, p=[0.70, 0.23, 0.06, 0.01])
    config_level = rng.choice(["低配", "中配", "高配"], size=n, p=[0.24, 0.51, 0.25])
    official_certified = rng.choice(["是", "否"], size=n, p=[0.34, 0.66])
    warranty_months = np.maximum(0, rng.normal(36 - age_years * 4, 8, n)).round().astype(int)
    days_on_market = np.maximum(3, rng.normal(35 + age_years * 5 + mileage_km / 7000 + accident_count * 12, 18, n)).round().astype(int)

    battery_health = np.where(
        np.isin(energy_type, ["纯电", "新能源", "增程"]),
        np.clip(rng.normal(96 - age_years * 2.0 - mileage_km / 60000 - accident_count * 1.5, 3.2, n), 68, 100),
        np.nan,
    )
    battery_health_for_model = np.where(np.isnan(battery_health), 88, battery_health)
    battery_rental = np.where(brand == "NIO", rng.choice(["是", "否"], size=n, p=[0.36, 0.64]), "否")

    series = []
    for b in brand:
        if b == "NIO":
            series.append(rng.choice(nio_series, p=[0.28, 0.20, 0.24, 0.12, 0.16]))
        else:
            series.append(f"{b}-{rng.choice(other_series)}")
    series = np.array(series)

    original_price = np.array([brand_base_price[b] for b in brand]) * rng.normal(1.0, 0.09, n)
    original_price += pd.Series(config_level).map({"低配": -25000, "中配": 0, "高配": 42000}).to_numpy()

    config_bonus = pd.Series(config_level).map({"低配": -0.035, "中配": 0.0, "高配": 0.055}).to_numpy()
    city_bonus = pd.Series(city).map(
        {
            "上海": 0.030,
            "北京": 0.020,
            "深圳": 0.025,
            "杭州": 0.015,
            "广州": 0.012,
            "成都": 0.000,
            "武汉": -0.010,
            "南京": 0.005,
            "苏州": 0.010,
        }
    ).to_numpy()
    energy_bonus = pd.Series(energy_type).map({"纯电": 0.020, "新能源": 0.010, "增程": 0.025, "燃油": 0.000}).to_numpy()
    certified_bonus = np.where(official_certified == "是", 0.025, 0)
    battery_rental_penalty = np.where(battery_rental == "是", -0.030, 0)
    warranty_bonus = np.minimum(warranty_months, 36) / 36 * 0.018
    days_penalty = np.clip((days_on_market - 45) / 120 * 0.035, 0, 0.06)

    residual_rate = (
        0.88
        - age_years * 0.073
        - mileage_km / 100000 * 0.082
        - accident_count * 0.088
        - (owner_count - 1) * 0.034
        + np.array([brand_residual_bonus[b] for b in brand])
        + config_bonus
        + city_bonus
        + energy_bonus
        + certified_bonus
        + battery_rental_penalty
        + warranty_bonus
        - days_penalty
        + (battery_health_for_model - 88) * 0.0032
        + rng.normal(0, 0.033, n)
    )
    residual_rate = np.clip(residual_rate, 0.18, 0.92)
    transaction_price = original_price * residual_rate

    market_reference_rate = (
        0.86
        - age_years * 0.070
        - mileage_km / 100000 * 0.075
        - accident_count * 0.078
        + energy_bonus
        + rng.normal(0, 0.030, n)
    )
    market_reference_price = original_price * np.clip(market_reference_rate, 0.18, 0.90)
    price_gap_vs_market = (transaction_price - market_reference_price) / market_reference_price

    risk_score = (
        age_years * 7
        + mileage_km / 6000
        + accident_count * 18
        + (owner_count - 1) * 9
        + np.where(battery_health_for_model < 82, 16, 0)
        + np.where(days_on_market > 75, 12, 0)
        + np.where(price_gap_vs_market < -0.08, 10, 0)
    )
    risk_level = pd.cut(risk_score, bins=[-1, 45, 70, 999], labels=["低风险", "中风险", "高风险"]).astype(str)

    return pd.DataFrame(
        {
            "car_id": [f"CAR{i:05d}" for i in range(1, n + 1)],
            "brand": brand,
            "series": series,
            "city": city,
            "energy_type": energy_type,
            "age_years": age_years,
            "mileage_km": mileage_km,
            "accident_count": accident_count,
            "maintenance_count": maintenance_count,
            "owner_count": owner_count,
            "config_level": config_level,
            "official_certified": official_certified,
            "battery_rental": battery_rental,
            "warranty_months": warranty_months,
            "battery_health": np.round(battery_health_for_model, 1),
            "days_on_market": days_on_market,
            "original_price": np.round(original_price, 0).astype(int),
            "market_reference_price": np.round(market_reference_price, 0).astype(int),
            "transaction_price": np.round(transaction_price, 0).astype(int),
            "price_gap_vs_market": np.round(price_gap_vs_market, 4),
            "residual_rate": np.round(residual_rate, 4),
            "risk_level": risk_level,
        }
    )


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = make_data()
    dictionary = pd.DataFrame(
        [
            ["car_id", "车辆唯一编号"],
            ["brand", "品牌"],
            ["series", "车系"],
            ["city", "成交城市"],
            ["energy_type", "能源类型"],
            ["age_years", "车龄"],
            ["mileage_km", "累计里程"],
            ["accident_count", "事故次数"],
            ["maintenance_count", "保养次数"],
            ["owner_count", "车主数"],
            ["config_level", "配置等级"],
            ["official_certified", "是否官方认证二手车"],
            ["battery_rental", "是否电池租用方案"],
            ["warranty_months", "剩余质保月数"],
            ["battery_health", "电池健康度，燃油车使用行业默认参考值"],
            ["days_on_market", "在售天数"],
            ["original_price", "新车原价"],
            ["market_reference_price", "市场参考价"],
            ["transaction_price", "成交价"],
            ["price_gap_vs_market", "成交价相对市场参考价差异"],
            ["residual_rate", "残值率，成交价 / 新车原价"],
            ["risk_level", "基于车况与周转的风险分层"],
        ],
        columns=["field", "description"],
    )
    with pd.ExcelWriter(OUTPUT, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="used_cars", index=False)
        dictionary.to_excel(writer, sheet_name="data_dictionary", index=False)
    print(OUTPUT)


if __name__ == "__main__":
    main()
