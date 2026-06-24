# -*- coding: utf-8 -*-
"""
出租车GPS数据处理系统 - 通用工具函数
"""
import math
import time
import sys
from datetime import datetime, timedelta

import pandas as pd
import numpy as np


def haversine_distance(lon1, lat1, lon2, lat2):
    """
    使用Haversine公式计算两点间的地球表面距离（单位：km）

    Args:
        lon1, lat1: 起点经纬度（度）
        lon2, lat2: 终点经纬度（度）

    Returns:
        距离（千米）
    """
    R = 6371.0  # 地球半径（km）
    lon1, lat1, lon2, lat2 = map(math.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def haversine_distance_vectorized(lon1, lat1, lon2, lat2):
    """
    向量化版本的Haversine距离计算（适用于numpy数组/pandas Series）

    Args:
        lon1, lat1: 起点经纬度数组（度）
        lon2, lat2: 终点经纬度数组（度）

    Returns:
        距离数组（千米）
    """
    R = 6371.0
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1 - a))
    return R * c


def parse_time_str(time_str, base_date="2016-01-01"):
    """
    解析时间字符串 HH:MM:SS 为完整datetime

    数据中时间无日期，以车辆两次GPS记录之间时间回退作为日期变更标志。
    这里先统一用基准日期，日期推断在清洗阶段由车辆分组逻辑处理。

    Args:
        time_str: "HH:MM:SS" 格式的时间字符串
        base_date: 基准日期字符串

    Returns:
        datetime对象
    """
    parts = time_str.strip().split(":")
    if len(parts) != 3:
        return pd.NaT
    h, m, s = map(int, parts)
    dt = datetime.strptime(base_date, "%Y-%m-%d")
    return dt.replace(hour=h, minute=m, second=s)


def infer_date_by_time_rollback(df, base_date="2016-01-01"):
    """
    根据时间回退推断日期变更。
    当后一条记录的时间戳 < 前一条记录时，认为进入新的一天。

    Args:
        df: 已排序的DataFrame（需包含 datetime 列）
        base_date: 基准日期

    Returns:
        添加了完整datetime的Series
    """
    base = datetime.strptime(base_date, "%Y-%m-%d")
    dates = [base]
    day_offset = 0

    for i in range(1, len(df)):
        prev_dt = df.iloc[i - 1]["datetime"]
        curr_dt = df.iloc[i]["datetime"]
        # 如果时间回退（当前时间 < 上一条时间），进入新的一天
        if (curr_dt.hour * 3600 + curr_dt.minute * 60 + curr_dt.second <
                prev_dt.hour * 3600 + prev_dt.minute * 60 + prev_dt.second):
            day_offset += 1
        dates.append(base + timedelta(days=day_offset))

    return pd.Series(dates, index=df.index)


def print_progress(current, total, prefix="", suffix=""):
    """控制台进度条"""
    bar_len = 40
    filled = int(round(bar_len * current / float(total)))
    bar = "█" * filled + "-" * (bar_len - filled)
    percent = round(100.0 * current / float(total), 1)
    sys.stdout.write(f"\r{prefix} |{bar}| {percent}% {suffix}")
    sys.stdout.flush()
    if current == total:
        sys.stdout.write("\n")


def classify_distance(dis_km):
    """
    按距离分类

    Args:
        dis_km: 行程距离（km）

    Returns:
        "short" / "middle" / "far"
    """
    from config import SHORT_TRIP_THRESHOLD, MEDIUM_TRIP_THRESHOLD
    if dis_km < SHORT_TRIP_THRESHOLD:
        return "short"
    elif dis_km < MEDIUM_TRIP_THRESHOLD:
        return "middle"
    else:
        return "far"
