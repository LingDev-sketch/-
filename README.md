# NIO Used Car Residual Value Analytics

二手车残值预测与定价分析项目，面向汽车行业数据分析、价格策略分析、残值预测、经营分析岗位。

这个项目模拟汽车企业官方二手车业务场景：业务团队需要根据车辆品牌、车系、城市、车龄、里程、事故、保养、电池健康度、官方认证、市场参考价等信息，判断一台车合理的残值率、建议价格区间和风险等级。

## 项目亮点

- 使用 Python / Pandas 构建二手车交易分析数据集
- 基于车龄、里程、事故、电池健康度、官方认证、市场参考价等字段进行特征工程
- 对比 Linear Regression、Random Forest、GBDT 三类回归模型
- 使用 MAE、RMSE、R2 评估残值预测效果
- 通过特征扰动分析解释影响残值的关键因素
- 使用 Streamlit 搭建业务工具，支持单车估价、风险车辆识别、业务建议输出

## 业务问题

这个项目回答三个业务问题：

1. 一台二手车现在大概值多少钱？
2. 哪些因素最影响车辆残值？
3. 哪些车辆存在低残值、高风险、长库龄问题，需要优先处理？

## 目录结构

```text
used_car_residual_value_project/
  app.py
  generate_data.py
  requirements.txt
  README.md
  data/
    used_car_transactions.xlsx
```

## 运行方式

```bash
pip install -r requirements.txt
python generate_data.py
streamlit run app.py
```

## 字段说明

| 字段 | 含义 |
|---|---|
| brand | 品牌 |
| series | 车系 |
| city | 成交城市 |
| energy_type | 能源类型 |
| age_years | 车龄 |
| mileage_km | 累计里程 |
| accident_count | 事故次数 |
| maintenance_count | 保养次数 |
| owner_count | 车主数 |
| config_level | 配置等级 |
| official_certified | 是否官方认证 |
| battery_rental | 是否电池租用 |
| warranty_months | 剩余质保月数 |
| battery_health | 电池健康度 |
| days_on_market | 在售天数 |
| original_price | 新车原价 |
| market_reference_price | 市场参考价 |
| transaction_price | 成交价 |
| residual_rate | 残值率，成交价 / 新车原价 |
| risk_level | 车辆风险等级 |

## 面试讲法

我做了一个二手车残值预测与定价分析项目，模拟汽车企业官方二手车业务中的收车估价、库存风险识别和定价策略场景。

数据层面，我构建了包含品牌、车系、城市、能源类型、车龄、里程、事故次数、保养次数、车主数、配置、官方认证、电池租用、剩余质保、电池健康度、在售天数、市场参考价和成交价的数据集，并用成交价除以新车原价得到残值率。

建模层面，我使用 Python 和 scikit-learn，对比了线性回归、随机森林和 GBDT 三类回归模型，用 MAE、RMSE、R2 评估模型效果，并通过特征扰动分析解释影响残值预测的关键因素。

业务落地层面，我把模型做成了一个 Streamlit 工具。业务人员可以输入单台车的车况信息，系统输出预测残值率、建议价格区间、风险等级和定价解释。同时看板还能识别高风险车辆和长库龄车辆，用于支持收车定价、库存周转和销售策略。

这个项目的重点不是把自己包装成算法工程师，而是体现我能把业务问题拆成数据特征、用模型做预测，再把预测结果转成业务可执行建议。
