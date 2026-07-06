from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "used_car_transactions.xlsx"
TARGET = "residual_rate"

NUMERIC_FEATURES = [
    "age_years",
    "mileage_km",
    "accident_count",
    "maintenance_count",
    "owner_count",
    "warranty_months",
    "battery_health",
    "days_on_market",
    "original_price",
    "market_reference_price",
    "price_gap_vs_market",
]
CATEGORICAL_FEATURES = [
    "brand",
    "series",
    "city",
    "energy_type",
    "config_level",
    "official_certified",
    "battery_rental",
]
FEATURE_COLS = CATEGORICAL_FEATURES + NUMERIC_FEATURES


st.set_page_config(
    page_title="NIO Used Car Residual Value Analytics",
    page_icon=":material/directions_car:",
    layout="wide",
)


def money_text(value: float) -> str:
    return f"{value / 10000:.1f}万"


def pct_text(value: float) -> str:
    return f"{value:.1%}"


@st.cache_data
def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        st.error("未找到示例数据，请先运行 `python generate_data.py`。")
        st.stop()
    return pd.read_excel(DATA_PATH, sheet_name="used_cars")


def data_signature(df: pd.DataFrame) -> str:
    return f"{len(df)}-{round(float(df[TARGET].mean()), 6)}-{round(float(df['transaction_price'].mean()), 2)}"


@st.cache_resource
def train_models_cached(signature: str, _df: pd.DataFrame):
    _ = signature
    return train_models(_df)


def train_models(df: pd.DataFrame):
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler

    X = df[FEATURE_COLS].copy()
    y = df[TARGET].copy()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=260, random_state=42, min_samples_leaf=8),
        "GBDT": GradientBoostingRegressor(random_state=42),
    }

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    rows = []
    fitted = {}
    packs = {}

    for name, estimator in models.items():
        pipe = Pipeline([("preprocessor", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        rows.append(
            {
                "model": name,
                "MAE": mean_absolute_error(y_test, pred),
                "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
                "R2": r2_score(y_test, pred),
            }
        )
        fitted[name] = pipe
        packs[name] = {"X_test": X_test, "y_test": y_test, "pred": pred}

    metrics = pd.DataFrame(rows).sort_values("R2", ascending=False)
    best_name = str(metrics.iloc[0]["model"])
    return metrics, best_name, fitted[best_name], packs[best_name]


def permutation_importance(model, X: pd.DataFrame, y: pd.Series, baseline_pred: np.ndarray) -> pd.DataFrame:
    from sklearn.metrics import mean_absolute_error

    rng = np.random.default_rng(42)
    baseline = mean_absolute_error(y, baseline_pred)
    rows = []
    for col in X.columns:
        sample = X.copy()
        sample[col] = rng.permutation(sample[col].to_numpy())
        score = mean_absolute_error(y, model.predict(sample)) - baseline
        rows.append({"feature": col, "importance": score})
    return pd.DataFrame(rows).sort_values("importance", ascending=False)


def risk_level_from_inputs(age_years: int, mileage_km: int, accident_count: int, owner_count: int, battery_health: float, days_on_market: int) -> str:
    score = (
        age_years * 7
        + mileage_km / 6000
        + accident_count * 18
        + (owner_count - 1) * 9
        + (16 if battery_health < 82 else 0)
        + (12 if days_on_market > 75 else 0)
    )
    if score >= 70:
        return "高风险"
    if score >= 45:
        return "中风险"
    return "低风险"


def price_band(pred_rate: float, original_price: float, risk_level: str) -> tuple[float, float, float]:
    center = pred_rate * original_price
    if risk_level == "高风险":
        return center * 0.94, center, center * 1.02
    if risk_level == "中风险":
        return center * 0.96, center, center * 1.04
    return center * 0.98, center, center * 1.06


def build_business_actions(df: pd.DataFrame, metrics: pd.DataFrame, importance: pd.DataFrame) -> list[str]:
    best = metrics.iloc[0]
    top_features = "、".join(importance.head(5)["feature"].tolist())
    high_risk = df[df["risk_level"] == "高风险"]
    slow_cars = df[df["days_on_market"] >= 75]
    nio = df[df["brand"] == "NIO"]
    nio_rate = nio["residual_rate"].mean() if len(nio) else df["residual_rate"].mean()

    return [
        f"当前最佳模型为 {best['model']}，测试集 MAE 为 {pct_text(best['MAE'])}，R2 为 {best['R2']:.3f}。该模型适合作为业务估价参考，但最终收车价仍需结合线下车况检测。",
        f"残值预测的关键影响因素集中在 {top_features}。面试时可以强调：残值不是单一价格问题，而是车龄、里程、事故、认证、市场参考价、电池健康度共同作用的结果。",
        f"NIO样本平均残值率为 {pct_text(nio_rate)}。可以继续按车系、城市、电池租用方案、官方认证维度拆解，识别哪些车源更适合重点收车。",
        f"当前筛选范围内高风险车辆 {len(high_risk)} 台，长库龄车辆 {len(slow_cars)} 台。建议在收车端设置风险折扣，在销售端对长库龄车辆优先做价格复核和促销处理。",
        "业务落地方式：把模型做成内部估价工具，输入车辆基本信息后输出预测残值率、建议价格区间、风险等级和定价解释，用于支持收车、定价、库存周转和销售策略。",
    ]


def validate_columns(df: pd.DataFrame) -> None:
    required = FEATURE_COLS + [TARGET, "transaction_price", "risk_level", "car_id"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        st.error(f"数据缺少必要字段：{', '.join(missing)}")
        st.stop()


st.title("蔚来方向｜二手车残值预测与定价分析工具")
st.caption("面向汽车数据分析岗位：残值预测、价格策略、风险车识别、库存周转与业务建议输出。")

with st.expander("项目定位", expanded=False):
    st.markdown(
        """
这个项目模拟汽车企业官方二手车业务中的残值预测场景。项目重点不是追求复杂算法，而是把预测结果转成业务能使用的估价、风险分层和库存管理建议。

核心流程：读取二手车交易数据 → 构建车龄、里程、事故、认证、电池健康度、市场价格差异等特征 → 对比回归模型 → 评估预测效果 → 输出单车估价和业务建议。
        """
    )

uploaded = st.file_uploader("可选：上传自己的二手车交易 Excel", type=["xlsx"])
try:
    if uploaded is not None:
        df = pd.read_excel(uploaded, sheet_name="used_cars")
        st.info(f"当前数据源：用户上传文件 `{uploaded.name}`")
    else:
        df = load_data()
        st.info(f"当前数据源：项目示例数据 `{DATA_PATH.name}`")
except Exception as exc:
    st.error(f"数据读取失败：{exc}")
    st.stop()

validate_columns(df)

with st.sidebar:
    st.header("筛选条件")
    brands = st.multiselect("品牌", sorted(df["brand"].dropna().unique()), default=sorted(df["brand"].dropna().unique()))
    cities = st.multiselect("城市", sorted(df["city"].dropna().unique()), default=sorted(df["city"].dropna().unique()))
    energies = st.multiselect("能源类型", sorted(df["energy_type"].dropna().unique()), default=sorted(df["energy_type"].dropna().unique()))
    max_age = st.slider("最大车龄", 1, int(df["age_years"].max()), int(df["age_years"].max()))
    nio_focus = st.toggle("只看 NIO 样本", value=False)

df_f = df[
    df["brand"].isin(brands)
    & df["city"].isin(cities)
    & df["energy_type"].isin(energies)
    & (df["age_years"] <= max_age)
].copy()
if nio_focus:
    df_f = df_f[df_f["brand"] == "NIO"].copy()

if df_f.empty:
    st.warning("当前筛选条件下没有数据。")
    st.stop()

metrics, best_name, best_model, pred_pack = train_models_cached(data_signature(df_f), df_f)
importance_df = permutation_importance(best_model, pred_pack["X_test"], pred_pack["y_test"], pred_pack["pred"])

avg_price = df_f["transaction_price"].mean()
avg_residual = df_f["residual_rate"].mean()
avg_age = df_f["age_years"].mean()
high_risk_rate = (df_f["risk_level"] == "高风险").mean()

k1, k2, k3, k4 = st.columns(4)
k1.metric("车辆样本", f"{len(df_f):,}")
k2.metric("平均成交价", money_text(avg_price))
k3.metric("平均残值率", pct_text(avg_residual))
k4.metric("高风险占比", pct_text(high_risk_rate))

tab_overview, tab_model, tab_pricing, tab_risk, tab_actions, tab_interview = st.tabs(
    ["业务概览", "模型评估", "单车估价", "风险车辆", "业务建议", "面试讲法"]
)

with tab_overview:
    c1, c2 = st.columns(2)
    with c1:
        brand_view = df_f.groupby("brand", as_index=False).agg(avg_residual=("residual_rate", "mean"), cars=("car_id", "count"))
        fig = px.bar(
            brand_view.sort_values("avg_residual", ascending=False),
            x="brand",
            y="avg_residual",
            color="brand",
            text=brand_view["avg_residual"].map(pct_text),
            title="不同品牌平均残值率",
        )
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.scatter(
            df_f,
            x="mileage_km",
            y="residual_rate",
            color="risk_level",
            size="transaction_price",
            hover_data=["brand", "series", "age_years", "battery_health", "days_on_market"],
            title="里程与残值率关系",
        )
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        age_view = df_f.groupby("age_years", as_index=False)["residual_rate"].mean()
        fig = px.line(age_view, x="age_years", y="residual_rate", markers=True, title="车龄越高，残值率通常越低")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
    with c4:
        nio_view = df_f[df_f["brand"] == "NIO"].groupby("series", as_index=False).agg(avg_residual=("residual_rate", "mean"), cars=("car_id", "count"))
        if nio_view.empty:
            st.info("当前筛选条件下没有 NIO 样本。")
        else:
            fig = px.bar(nio_view.sort_values("avg_residual", ascending=False), x="series", y="avg_residual", text=nio_view["avg_residual"].map(pct_text), title="NIO车系残值表现")
            fig.update_yaxes(tickformat=".0%")
            st.plotly_chart(fig, use_container_width=True)

with tab_model:
    display = metrics.copy()
    display["MAE"] = display["MAE"].map(pct_text)
    display["RMSE"] = display["RMSE"].map(pct_text)
    display["R2"] = display["R2"].map(lambda x: f"{x:.3f}")
    st.subheader(f"最佳模型：{best_name}")
    st.dataframe(display, use_container_width=True, hide_index=True)

    pred_df = pd.DataFrame({"真实残值率": pred_pack["y_test"], "预测残值率": pred_pack["pred"]})
    fig = px.scatter(pred_df, x="真实残值率", y="预测残值率", title="真实值 vs 预测值")
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

    fig = px.bar(importance_df.head(12), x="importance", y="feature", orientation="h", title="特征重要性：哪些因素最影响残值")
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

with tab_pricing:
    st.subheader("单车残值预测与建议价格区间")
    c1, c2, c3 = st.columns(3)
    with c1:
        brand = st.selectbox("品牌", sorted(df["brand"].unique()), index=sorted(df["brand"].unique()).index("NIO") if "NIO" in sorted(df["brand"].unique()) else 0)
        series_options = sorted(df[df["brand"] == brand]["series"].unique())
        series = st.selectbox("车系", series_options)
        city = st.selectbox("城市", sorted(df["city"].unique()))
        energy_type = st.selectbox("能源类型", sorted(df["energy_type"].unique()))
        config_level = st.selectbox("配置等级", ["低配", "中配", "高配"], index=1)
    with c2:
        age_years = st.slider("车龄", 1, 8, 3)
        mileage_km = st.number_input("累计里程 km", min_value=1000, max_value=260000, value=48000, step=1000)
        accident_count = st.number_input("事故次数", min_value=0, max_value=3, value=0, step=1)
        maintenance_count = st.number_input("保养次数", min_value=0, max_value=35, value=6, step=1)
        owner_count = st.number_input("车主数", min_value=1, max_value=4, value=1, step=1)
    with c3:
        official_certified = st.selectbox("官方认证", ["是", "否"])
        battery_rental = st.selectbox("电池租用方案", ["否", "是"])
        warranty_months = st.number_input("剩余质保月数", min_value=0, max_value=72, value=24, step=1)
        battery_health = st.number_input("电池健康度", min_value=60.0, max_value=100.0, value=91.0, step=1.0)
        original_price = st.number_input("新车原价", min_value=50000, max_value=900000, value=360000, step=10000)
        market_reference_price = st.number_input("市场参考价", min_value=30000, max_value=800000, value=230000, step=10000)
        days_on_market = st.number_input("在售天数", min_value=1, max_value=240, value=35, step=1)

    price_gap_vs_market = (market_reference_price - original_price * 0.62) / max(market_reference_price, 1)
    input_row = pd.DataFrame(
        [
            {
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
                "battery_health": battery_health,
                "days_on_market": days_on_market,
                "original_price": original_price,
                "market_reference_price": market_reference_price,
                "price_gap_vs_market": price_gap_vs_market,
            }
        ]
    )
    risk_level = risk_level_from_inputs(age_years, mileage_km, accident_count, owner_count, battery_health, days_on_market)
    pred_rate = float(best_model.predict(input_row)[0])
    low_price, center_price, high_price = price_band(pred_rate, original_price, risk_level)

    p1, p2, p3, p4 = st.columns(4)
    p1.metric("预测残值率", pct_text(pred_rate))
    p2.metric("预测成交价", money_text(center_price))
    p3.metric("建议价格区间", f"{money_text(low_price)} - {money_text(high_price)}")
    p4.metric("风险等级", risk_level)

    st.markdown(
        f"""
**定价解释：** 该车预测残值率为 **{pct_text(pred_rate)}**。结合车龄、里程、事故记录、电池健康度、官方认证和在售天数，当前风险等级为 **{risk_level}**。
如果用于收车定价，可优先参考 **{money_text(low_price)} - {money_text(high_price)}** 的价格区间，再结合实际车况检测、区域供需和库存压力做最终调整。
        """
    )

with tab_risk:
    st.subheader("高风险与长库龄车辆识别")
    risk_df = df_f.copy()
    risk_df["residual_rate_text"] = risk_df["residual_rate"].map(pct_text)
    risk_df["price_gap_text"] = risk_df["price_gap_vs_market"].map(pct_text)
    risk_order = {"高风险": 3, "中风险": 2, "低风险": 1}
    risk_df["risk_order"] = risk_df["risk_level"].map(risk_order).fillna(0)
    risk_df = risk_df.sort_values(["risk_order", "days_on_market", "residual_rate"], ascending=[False, False, True])
    cols = [
        "car_id",
        "brand",
        "series",
        "city",
        "age_years",
        "mileage_km",
        "accident_count",
        "battery_health",
        "days_on_market",
        "transaction_price",
        "residual_rate_text",
        "price_gap_text",
        "risk_level",
    ]
    st.dataframe(risk_df[cols].head(100), use_container_width=True, hide_index=True)
    st.download_button(
        "下载风险车辆清单",
        risk_df[cols].to_csv(index=False, encoding="utf-8-sig"),
        file_name="used_car_risk_list.csv",
        mime="text/csv",
    )

with tab_actions:
    st.subheader("自动业务分析总结")
    actions = build_business_actions(df_f, metrics, importance_df)
    for item in actions:
        st.markdown(f"- {item}")
    st.download_button("下载业务总结 TXT", "\n".join(actions), file_name="used_car_residual_summary.txt", mime="text/plain")

with tab_interview:
    st.subheader("面试时怎么完整讲这个项目")
    st.markdown(
        """
我做了一个二手车残值预测与定价分析项目，模拟汽车企业官方二手车业务中的收车估价、库存风险识别和定价策略场景。

数据层面，我构建了包含品牌、车系、城市、能源类型、车龄、里程、事故次数、保养次数、车主数、配置、官方认证、电池租用、剩余质保、电池健康度、在售天数、市场参考价和成交价的数据集，并用成交价除以新车原价得到残值率。

建模层面，我使用 Python 和 scikit-learn，对比了线性回归、随机森林和 GBDT 三类回归模型，用 MAE、RMSE、R2 评估模型效果，并通过特征扰动分析解释影响残值预测的关键因素。

业务落地层面，我把模型做成了一个 Streamlit 工具。业务人员可以输入单台车的车况信息，系统输出预测残值率、建议价格区间、风险等级和定价解释。同时看板还能识别高风险车辆和长库龄车辆，用于支持收车定价、库存周转和销售策略。

这个项目的重点不是把自己包装成算法工程师，而是体现我能把业务问题拆成数据特征、用模型做预测，再把预测结果转成业务可执行建议。
        """
    )

    st.subheader("面试官可能追问")
    st.markdown(
        """
- 为什么用残值率而不是直接预测成交价？
- 为什么车龄、里程、事故、电池健康度会影响残值？
- 你做了哪些特征工程？
- MAE、RMSE、R2 分别代表什么？
- 如果模型预测不准，你会怎么排查？
- 这个模型如何在真实企业里落地？
        """
    )
