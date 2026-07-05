from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "used_car_transactions.xlsx"
TARGET = "residual_rate"


st.set_page_config(
    page_title="二手车残值预测分析工具",
    page_icon="🚗",
    layout="wide",
)


def money_text(value: float) -> str:
    return f"{value / 10000:.1f}万"


def pct_text(value: float) -> str:
    return f"{value:.1%}"


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_excel(DATA_PATH, sheet_name="used_cars")


def train_models(df: pd.DataFrame, target: str):
    try:
        from sklearn.compose import ColumnTransformer
        from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LinearRegression
        from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
        from sklearn.model_selection import train_test_split
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler
    except ImportError as exc:
        st.error(f"缺少建模依赖：{exc}。请确认 requirements.txt 中包含 scikit-learn。")
        st.stop()

    feature_cols = [
        "brand",
        "series",
        "city",
        "energy_type",
        "age_years",
        "mileage_km",
        "accident_count",
        "maintenance_count",
        "owner_count",
        "config_level",
        "battery_health",
        "original_price",
    ]
    X = df[feature_cols]
    y = df[target]

    numeric_features = ["age_years", "mileage_km", "accident_count", "maintenance_count", "owner_count", "battery_health", "original_price"]
    categorical_features = ["brand", "series", "city", "energy_type", "config_level"]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    models = {
        "LR 线性回归": LinearRegression(),
        "RF 随机森林": RandomForestRegressor(n_estimators=180, random_state=42, min_samples_leaf=8),
        "GBDT 梯度提升": GradientBoostingRegressor(random_state=42),
    }

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    results = []
    fitted_models = {}
    predictions = None

    for name, model in models.items():
        pipe = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results.append(
            {
                "model": name,
                "MAE": mean_absolute_error(y_test, pred),
                "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
                "R2": r2_score(y_test, pred),
            }
        )
        fitted_models[name] = pipe
        if predictions is None or r2_score(y_test, pred) > predictions["r2"]:
            predictions = {"model": name, "pred": pred, "y_test": y_test, "X_test": X_test, "r2": r2_score(y_test, pred)}

    metrics = pd.DataFrame(results).sort_values("R2", ascending=False)
    best_name = metrics.iloc[0]["model"]
    best_model = fitted_models[best_name]
    return metrics, best_name, best_model, predictions


def permutation_importance_simple(model, X: pd.DataFrame, y: pd.Series, baseline_pred: np.ndarray) -> pd.DataFrame:
    from sklearn.metrics import mean_absolute_error

    rng = np.random.default_rng(42)
    baseline = mean_absolute_error(y, baseline_pred)
    rows = []
    for col in X.columns:
        X_perm = X.copy()
        X_perm[col] = rng.permutation(X_perm[col].to_numpy())
        pred = model.predict(X_perm)
        score_drop = mean_absolute_error(y, pred) - baseline
        rows.append({"feature": col, "importance": score_drop})
    return pd.DataFrame(rows).sort_values("importance", ascending=False)


def build_business_summary(df: pd.DataFrame, metrics: pd.DataFrame, importance: pd.DataFrame) -> list[str]:
    best = metrics.iloc[0]
    top_feature = importance.iloc[0]["feature"] if not importance.empty else "暂无"
    brand_residual = df.groupby("brand", as_index=False)["residual_rate"].mean().sort_values("residual_rate", ascending=False)
    best_brand = brand_residual.iloc[0]
    weak_brand = brand_residual.iloc[-1]
    high_risk = df[df["residual_rate"] < df["residual_rate"].quantile(0.2)]

    return [
        f"模型表现：当前最佳模型为 {best['model']}，测试集 MAE 为 {pct_text(best['MAE'])}，RMSE 为 {pct_text(best['RMSE'])}，R² 为 {best['R2']:.3f}。",
        f"关键驱动：特征扰动结果显示，当前对残值预测影响最大的字段是 {top_feature}，说明残值预测不能只看成交价，还需要结合车龄、里程、品牌、事故和配置等信息。",
        f"品牌表现：样本中 {best_brand['brand']} 平均残值率最高，为 {pct_text(best_brand['residual_rate'])}；{weak_brand['brand']} 平均残值率较低，为 {pct_text(weak_brand['residual_rate'])}，可进一步排查车龄、里程和事故结构。",
        f"风险车辆：低残值车辆共 {len(high_risk)} 台，建议优先关注高车龄、高里程、事故记录较多或多任车主车辆的定价和周转策略。",
        "业务建议：二手车残值预测项目的价值不只是输出价格，而是帮助业务识别高保值车型、低残值风险车和影响残值的关键因素，从而支持收车定价、库存周转和销售策略。",
    ]


st.title("二手车残值预测分析工具")
st.caption("模拟 NIO 二手车业务数据分析场景：残值预测、销售/价格分析、特征工程、模型评估和业务建议输出。")

with st.expander("项目说明", expanded=False):
    st.markdown(
        """
这个项目模拟二手车业务中的残值预测任务。数据包含品牌、车型、城市、能源类型、车龄、里程、事故记录、保养次数、车主数、配置、电池健康度、原价、成交价和残值率。

核心流程：

1. 数据清洗与特征整理
2. 构建残值率预测模型
3. 比较 LR、RF、GBDT 三类模型
4. 输出 MAE、RMSE、R²
5. 解释关键特征并形成业务建议
        """
    )

uploaded = st.file_uploader("临时上传二手车交易Excel", type=["xlsx"])
try:
    if uploaded is not None:
        df = pd.read_excel(uploaded, sheet_name="used_cars")
        st.info(f"当前数据源：用户上传文件 {uploaded.name}")
    else:
        df = load_data()
        st.info(f"当前数据源：仓库固定数据 `{DATA_PATH.name}`")
except Exception as exc:
    st.error(f"数据读取失败：{exc}")
    st.stop()

with st.sidebar:
    st.header("筛选条件")
    brands = st.multiselect("品牌", sorted(df["brand"].unique()), default=sorted(df["brand"].unique()))
    energy_types = st.multiselect("能源类型", sorted(df["energy_type"].unique()), default=sorted(df["energy_type"].unique()))
    max_age = st.slider("最大车龄", 1, int(df["age_years"].max()), int(df["age_years"].max()))

df_f = df[df["brand"].isin(brands) & df["energy_type"].isin(energy_types) & (df["age_years"] <= max_age)].copy()
if df_f.empty:
    st.warning("当前筛选条件下没有数据。")
    st.stop()

avg_price = df_f["transaction_price"].mean()
avg_residual = df_f["residual_rate"].mean()
avg_age = df_f["age_years"].mean()
avg_mileage = df_f["mileage_km"].mean()

col1, col2, col3, col4 = st.columns(4)
col1.metric("车辆样本", f"{len(df_f):,}")
col2.metric("平均成交价", money_text(avg_price))
col3.metric("平均残值率", pct_text(avg_residual))
col4.metric("平均车龄", f"{avg_age:.1f}年")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["业务概览", "模型评估", "特征重要性", "预测工具", "业务结论"])

with tab1:
    left, right = st.columns([1, 1])
    with left:
        brand_view = df_f.groupby("brand", as_index=False).agg(avg_residual=("residual_rate", "mean"), cars=("car_id", "count"))
        fig = px.bar(brand_view.sort_values("avg_residual", ascending=False), x="brand", y="avg_residual", text=brand_view["avg_residual"].map(pct_text), title="品牌平均残值率")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.scatter(df_f, x="mileage_km", y="residual_rate", color="brand", size="transaction_price", title="里程与残值率关系")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
    age_view = df_f.groupby("age_years", as_index=False)["residual_rate"].mean()
    fig = px.line(age_view, x="age_years", y="residual_rate", markers=True, title="车龄与平均残值率趋势")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    metrics, best_name, best_model, pred_pack = train_models(df_f, TARGET)
    display_metrics = metrics.copy()
    display_metrics["MAE"] = display_metrics["MAE"].map(pct_text)
    display_metrics["RMSE"] = display_metrics["RMSE"].map(pct_text)
    display_metrics["R2"] = display_metrics["R2"].map(lambda x: f"{x:.3f}")
    st.dataframe(display_metrics, use_container_width=True, hide_index=True)
    pred_df = pd.DataFrame({"真实残值率": pred_pack["y_test"], "预测残值率": pred_pack["pred"]})
    fig = px.scatter(pred_df, x="真实残值率", y="预测残值率", title=f"真实值 vs 预测值（{best_name}）")
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    metrics, best_name, best_model, pred_pack = train_models(df_f, TARGET)
    importance = permutation_importance_simple(best_model, pred_pack["X_test"], pred_pack["y_test"], pred_pack["pred"])
    fig = px.bar(importance, x="importance", y="feature", orientation="h", title=f"特征重要性（基于误差扰动，{best_name}）")
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(importance, use_container_width=True, hide_index=True)

with tab4:
    metrics, best_name, best_model, pred_pack = train_models(df_f, TARGET)
    st.subheader("单车残值预测")
    c1, c2, c3 = st.columns(3)
    with c1:
        brand = st.selectbox("品牌", sorted(df["brand"].unique()))
        city = st.selectbox("城市", sorted(df["city"].unique()))
        energy_type = st.selectbox("能源类型", sorted(df["energy_type"].unique()))
        config_level = st.selectbox("配置等级", ["低配", "中配", "高配"])
    with c2:
        age_years = st.slider("车龄", 1, 8, 3)
        mileage_km = st.number_input("里程 km", min_value=1000, max_value=250000, value=48000, step=1000)
        accident_count = st.number_input("事故次数", min_value=0, max_value=3, value=0, step=1)
        owner_count = st.number_input("车主数", min_value=1, max_value=4, value=1, step=1)
    with c3:
        maintenance_count = st.number_input("保养次数", min_value=0, max_value=30, value=5, step=1)
        battery_health = st.number_input("电池健康度", min_value=60.0, max_value=100.0, value=90.0, step=1.0)
        original_price = st.number_input("原价", min_value=50000, max_value=900000, value=320000, step=10000)
        series = f"{brand}-A"

    one = pd.DataFrame(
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
                "battery_health": battery_health,
                "original_price": original_price,
            }
        ]
    )
    pred_rate = float(best_model.predict(one)[0])
    pred_price = pred_rate * original_price
    st.metric("预测残值率", pct_text(pred_rate))
    st.metric("预测二手车价格", money_text(pred_price))

with tab5:
    metrics, best_name, best_model, pred_pack = train_models(df_f, TARGET)
    importance = permutation_importance_simple(best_model, pred_pack["X_test"], pred_pack["y_test"], pred_pack["pred"])
    summary = build_business_summary(df_f, metrics, importance)
    for item in summary:
        st.markdown(f"- {item}")
    st.download_button("下载业务结论TXT", "\n".join(summary), file_name="used_car_residual_summary.txt", mime="text/plain")
