# -*- coding: utf-8 -*-
"""
出租车GPS数据处理系统 - 预测模块

功能:
  a. 乘客需求预测 - 预测给定时间地点的乘客需求量
     模型: RandomForest回归器
     特征: 小时、经纬度、星期几、历史上车点密度

  b. ETA预测 - 预测行程的预计到达时间
     模型: XGBoost回归器
     特征: 起终点经纬度、欧氏距离、时间段
"""
import os
import warnings

import numpy as np
import pandas as pd
from datetime import datetime

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

from config import (
    OD_DATA_PATH, HOTSPOT_PATH, ANALYSIS_DIR, FIGURES_DIR,
    ensure_dirs, N_JOBS,
)

warnings.filterwarnings("ignore")

# 尝试导入XGBoost
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[警告] xgboost未安装，ETA预测将使用RandomForest替代")


def prepare_demand_features(od_df=None):
    """
    准备乘客需求预测的特征

    Args:
        od_df: OD数据

    Returns:
        (X, y) 特征矩阵和目标值
    """
    if od_df is None:
        if not os.path.exists(OD_DATA_PATH):
            return None, None
        od_df = pd.read_csv(OD_DATA_PATH, parse_dates=["O_time"])

    if len(od_df) == 0:
        return None, None

    # 按时间和空间网格统计需求量
    od_df = od_df.copy()
    od_df["hour"] = od_df["O_time"].dt.hour
    od_df["day_of_week"] = od_df["O_time"].dt.dayofweek

    # 空间网格化（保留3位小数，约100m精度）
    od_df["lat_grid"] = od_df["O_lat"].round(3)
    od_df["lng_grid"] = od_df["O_lng"].round(3)

    # 按 (hour, lat_grid, lng_grid) 统计需求量
    demand = od_df.groupby(["hour", "lat_grid", "lng_grid"]).size().reset_index(name="demand")

    if len(demand) < 100:
        print("  样本量过小，跳过预测")
        return None, None

    X = demand[["hour", "lat_grid", "lng_grid"]].values
    y = demand["demand"].values

    return X, y


def train_passenger_demand_model(X, y):
    """
    训练乘客需求预测模型 (RandomForest)

    Args:
        X: 特征矩阵
        y: 目标值

    Returns:
        (model, metrics) 训练好的模型和评估指标
    """
    print("\n" + "=" * 60)
    print("[预测A] 乘客需求预测 - RandomForest")
    print("=" * 60)

    if X is None or len(X) < 100:
        print("  数据不足，跳过模型训练")
        return None, None

    # 划分训练/测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 训练RandomForest模型
    model = RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_split=10,
        min_samples_leaf=5,
        n_jobs=N_JOBS,
        random_state=42,
    )
    model.fit(X_train_scaled, y_train)

    # 评估
    y_pred = model.predict(X_test_scaled)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    # 特征重要性
    feature_names = ["hour", "lat_grid", "lng_grid"]
    importances = model.feature_importances_

    print(f"  测试集 MAE: {mae:.2f}")
    print(f"  测试集 RMSE: {rmse:.2f}")
    print(f"  测试集 R2: {r2:.4f}")
    print(f"  特征重要性:")
    for name, imp in zip(feature_names, importances):
        print(f"    {name}: {imp:.4f}")

    # 保存模型评估结果
    metrics = {
        "model": "RandomForestRegressor",
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2": round(r2, 4),
        "feature_importance": dict(zip(feature_names, importances.round(4))),
    }

    # 保存评估指标到CSV
    metrics_df = pd.DataFrame([metrics])
    metrics_path = os.path.join(ANALYSIS_DIR, "demand_prediction_metrics.csv")
    metrics_df.to_csv(metrics_path, index=False, encoding="utf-8-sig")
    print(f"  输出: {metrics_path}")

    return model, metrics


def prepare_eta_features(od_df=None):
    """
    准备ETA预测的特征

    Args:
        od_df: OD数据

    Returns:
        (X, y) 特征矩阵和目标值（行程时长_秒）
    """
    if od_df is None:
        if not os.path.exists(OD_DATA_PATH):
            return None, None
        od_df = pd.read_csv(OD_DATA_PATH, parse_dates=["O_time"])

    if len(od_df) == 0:
        return None, None

    # 特征工程
    od_df = od_df.copy()
    od_df["hour"] = od_df["O_time"].dt.hour
    od_df["day_of_week"] = od_df["O_time"].dt.dayofweek

    # 起点和终点之间的欧氏距离（近似）
    od_df["dlon"] = od_df["D_lng"] - od_df["O_lng"]
    od_df["dlat"] = od_df["D_lat"] - od_df["O_lat"]
    od_df["euclidean_dist"] = np.sqrt(od_df["dlon"]**2 + od_df["dlat"]**2)

    # 过滤异常数据
    od_valid = od_df[
        (od_df["OD_TIME_s"] > 30) &
        (od_df["OD_TIME_s"] < 3600) &
        (od_df["OD_Dis_km"] > 0.1) &
        (od_df["OD_Dis_km"] < 50)
    ]

    if len(od_valid) < 100:
        print("  有效样本量过小")
        return None, None

    feature_cols = ["O_lng", "O_lat", "D_lng", "D_lat", "euclidean_dist", "hour", "day_of_week", "OD_Dis_km"]
    X = od_valid[feature_cols].values
    y = od_valid["OD_TIME_s"].values

    return X, y


def train_eta_model(X, y):
    """
    训练ETA预测模型

    优先使用XGBoost，不可用时回退到RandomForest

    Args:
        X: 特征矩阵
        y: 目标值（行程时长，秒）

    Returns:
        (model, metrics)
    """
    print("\n" + "=" * 60)
    print("[预测B] ETA预测（预计到达时间）")
    print("=" * 60)

    if X is None or len(X) < 100:
        print("  数据不足，跳过模型训练")
        return None, None

    # 划分训练/测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 模型选择
    if XGBOOST_AVAILABLE:
        model = XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            n_jobs=N_JOBS,
            random_state=42,
        )
        model_name = "XGBoost"
    else:
        model = RandomForestRegressor(
            n_estimators=100,
            max_depth=15,
            n_jobs=N_JOBS,
            random_state=42,
        )
        model_name = "RandomForest（XGBoost回退）"

    print(f"  使用模型: {model_name}")
    model.fit(X_train_scaled, y_train)

    # 评估
    y_pred = model.predict(X_test_scaled)
    mae = mean_absolute_error(y_test, y_pred)  # 秒
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    feature_names = ["O_lng", "O_lat", "D_lng", "D_lat", "euclidean_dist", "hour", "day_of_week", "OD_Dis_km"]

    print(f"  测试集 MAE: {mae:.1f} 秒 ({mae/60:.1f} 分钟)")
    print(f"  测试集 RMSE: {rmse:.1f} 秒 ({rmse/60:.1f} 分钟)")
    print(f"  测试集 R2: {r2:.4f}")

    # 特征重要性
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        print(f"  特征重要性:")
        for name, imp in zip(feature_names, importances):
            print(f"    {name}: {imp:.4f}")

    metrics = {
        "model": model_name,
        "MAE_seconds": round(mae, 1),
        "MAE_minutes": round(mae / 60, 1),
        "RMSE_seconds": round(rmse, 1),
        "RMSE_minutes": round(rmse / 60, 1),
        "R2": round(r2, 4),
    }

    out_path = os.path.join(ANALYSIS_DIR, "eta_prediction_metrics.csv")
    pd.DataFrame([metrics]).to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"  输出: {out_path}")

    return model, metrics


def run_all_prediction():
    """运行全部预测"""
    ensure_dirs()

    # 加载OD数据
    if not os.path.exists(OD_DATA_PATH):
        print("OD数据不存在，无法进行预测")
        return {}

    od_df = pd.read_csv(OD_DATA_PATH, parse_dates=["O_time"])
    print(f"加载OD数据: {len(od_df):,} 条记录")

    results = {}

    # A. 乘客需求预测
    X_demand, y_demand = prepare_demand_features(od_df)
    demand_result = train_passenger_demand_model(X_demand, y_demand)
    results["demand_prediction"] = demand_result

    # B. ETA预测
    X_eta, y_eta = prepare_eta_features(od_df)
    eta_result = train_eta_model(X_eta, y_eta)
    results["eta_prediction"] = eta_result

    print("\n全部预测完成!")
    return results


if __name__ == "__main__":
    run_all_prediction()
