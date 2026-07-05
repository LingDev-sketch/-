# 二手车残值预测分析工具

这是一个面向二手车业务数据分析、残值预测、销售/价格预测岗位的练习项目，模拟汽车企业二手车业务中的残值建模和业务分析流程。

## 对应岗位能力

- 二手车业务数据分析：成交价、残值率、品牌、车龄、里程、事故、保养、配置等维度
- 机器学习建模：LR、RF、GBDT 三类回归模型
- 特征工程：类别编码、缺失值处理、标准化、时间/里程/事故/配置等业务特征
- 模型评估：MAE、RMSE、R²
- 模型解释：特征重要性、残值驱动因素分析
- 业务输出：高保值车型识别、低残值风险车识别、定价和周转建议

## 数据字段

固定读取：

```text
data/used_car_transactions.xlsx
```

核心字段：

- `brand`：品牌
- `series`：车型系列
- `city`：城市
- `energy_type`：能源类型
- `age_years`：车龄
- `mileage_km`：里程
- `accident_count`：事故次数
- `maintenance_count`：保养次数
- `owner_count`：车主数
- `config_level`：配置等级
- `battery_health`：电池健康度
- `original_price`：原价
- `transaction_price`：成交价
- `residual_rate`：残值率

## 启动方式

```bash
pip install -r requirements.txt
python generate_data.py
streamlit run app.py
```

## 面试讲法

这个项目模拟二手车业务中的残值预测场景。项目先构造包含车辆基础信息、使用情况、车况、配置和成交价格的数据集，再使用 Python/Pandas 完成数据整理，并通过 scikit-learn 构建残值率预测模型。

我在项目中对比了线性回归、随机森林和梯度提升模型，使用 MAE、RMSE 和 R² 评估模型效果，并通过特征扰动方式解释哪些因素更影响残值预测。最终输出品牌残值表现、低残值风险车辆和定价/周转建议。

这个项目的重点不是单纯追求模型精度，而是把机器学习结果转化为业务可用结论，帮助二手车业务判断车辆估值、收车定价和库存周转策略。

## 后续可扩展

- 增加 XGBoost / LightGBM
- 增加真实二手车平台公开数据
- 增加销售周期预测
- 增加价格带分层分析
- 增加模型监控和定期重训机制
- 将预测结果导出为业务跟进清单
