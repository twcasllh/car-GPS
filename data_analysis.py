# -*- coding: utf-8 -*-
"""
出租车GPS数据处理系统 - 数据分析模块

功能:
  1. OD数据提取 - 根据载客状态变化提取上下客点
  2. 上客点密度聚类 - DBSCAN聚类分析空间分布热点
  3. 乘客时间分布 - 按时间窗口统计上客数量
  4. 订单距离-时长分布 - OD对的里程和时间分布
  5. 道路平均速度 - 按时间段计算平均行程速度
  6. 载客车辆数量统计 - 1分钟窗口统计
  7. 出行距离分类 - 短途/中途/长途
"""
import os
import gc
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN

from config import (
    CLEANED_DATA_PATH,
    OD_DATA_PATH, HOTSPOT_PATH, PASSENGER_TIME_DIST_PATH,
    OD_DISTANCE_TIME_PATH, ROAD_SPEED_PATH,
    OCCUPIED_VEHICLE_PATH, TRIP_DISTANCE_CLASS_PATH,
    ANALYSIS_DIR,
    DBSCAN_EPS, DBSCAN_MIN_SAMPLES, CLUSTER_SAMPLE_SIZE,
    SHORT_TRIP_THRESHOLD, MEDIUM_TRIP_THRESHOLD,
    CHUNKSIZE, N_JOBS, ensure_dirs,
)
from utils import haversine_distance_vectorized, print_progress

warnings.filterwarnings("ignore")


def extract_od_data(cleaned_path=None):
    """
    提取OD数据（上客点→下客点）

    思路:
      1. 按车辆分组，按时间排序
      2. 检测载客状态变化: 0→1 为上客点(O), 1→0 为下客点(D)
      3. 按时间先后匹配O-D对
      4. 计算OD时长和距离

    Args:
        cleaned_path: 清洗后数据路径

    Returns:
        pd.DataFrame: OD数据
    """
    if cleaned_path is None:
        cleaned_path = CLEANED_DATA_PATH

    print("\n" + "=" * 60)
    print("[分析1] OD数据提取")
    print("=" * 60)

    od_records = []

    # 分块读取，按车辆处理
    reader = pd.read_csv(
        cleaned_path,
        dtype={"vehicle_id": "int32", "occupancy": "int8"},
        parse_dates=["datetime"],
        chunksize=CHUNKSIZE,
    )

    # 为了正确处理跨chunk的车辆数据，需要累积每辆车最后的状态
    # 这里采用两阶段简化策略：每chunk内独立处理车辆，边界处可能丢失少量OD对
    # 对于实训场景，这个精度损失可接受

    total_chunks = 0
    for chunk in reader:
        total_chunks += 1

        if len(chunk) == 0:
            continue

        # 按车辆分组
        for vid, group in chunk.groupby("vehicle_id", sort=False):
            group = group.sort_values("datetime")

            if len(group) < 2:
                continue

            occ = group["occupancy"].values
            times = group["datetime"].values
            lons = group["longitude"].values
            lats = group["latitude"].values
            speeds = group["speed"].values

            # 找状态变化点
            i = 0
            while i < len(occ) - 1:
                # 寻找上客点: 0→1
                if occ[i] == 0 and occ[i + 1] == 1:
                    o_idx = i + 1
                    # 在上客点之后寻找下客点: 1→0
                    for j in range(o_idx, len(occ) - 1):
                        if occ[j] == 1 and occ[j + 1] == 0:
                            d_idx = j + 1

                            # 计算OD信息
                            o_time = times[o_idx]
                            d_time = times[d_idx]
                            time_diff_s = (d_time - o_time) / np.timedelta64(1, 's')

                            # 跳过异常时长（负数或太长）
                            if time_diff_s <= 0 or time_diff_s > 7200:  # 最多2小时
                                i = d_idx
                                break

                            dis_km = haversine_distance_vectorized(
                                lons[o_idx], lats[o_idx],
                                lons[d_idx], lats[d_idx]
                            )

                            # 跳过异常短的距离
                            if dis_km < 0.05:
                                i = d_idx
                                break

                            od_records.append({
                                "O_COMMADDR": vid,
                                "O_time": o_time,
                                "O_lat": lats[o_idx],
                                "O_lng": lons[o_idx],
                                "O_HEAD": 0.0,  # 数据中无方向字段，填0
                                "O_SPEED": speeds[o_idx],
                                "O_FLAG": int(occ[o_idx]),
                                "D_time": d_time,
                                "D_lat": lats[d_idx],
                                "D_lng": lons[d_idx],
                                "D_HEAD": 0.0,
                                "D_SPEED": speeds[d_idx],
                                "D_FLAG": int(occ[d_idx]),
                                "OD_TIME_s": round(time_diff_s, 1),
                                "OD_Dis_km": round(dis_km, 4),
                            })
                            i = d_idx
                            break
                    else:
                        i = len(occ)
                else:
                    i += 1

        if total_chunks % 10 == 0:
            print(f"  已处理 {total_chunks} 个chunk, 累计OD对: {len(od_records):,}")

    od_df = pd.DataFrame(od_records)
    print(f"  共提取 {len(od_df):,} 个OD对")

    if len(od_df) > 0:
        od_df.to_csv(OD_DATA_PATH, index=False, encoding="utf-8-sig")
        print(f"  输出: {OD_DATA_PATH}")

    return od_df


def cluster_pickup_hotspots(od_df=None):
    """
    使用DBSCAN对上客点进行密度聚类

    Args:
        od_df: OD数据DataFrame

    Returns:
        pd.DataFrame: 聚类结果（经纬度、簇标签、时段）
    """
    print("\n" + "=" * 60)
    print("[分析2] 上客点DBSCAN密度聚类")
    print("=" * 60)

    if od_df is None:
        if not os.path.exists(OD_DATA_PATH):
            print("  OD数据文件不存在，跳过聚类分析")
            return None
        od_df = pd.read_csv(OD_DATA_PATH, parse_dates=["O_time"])

    if len(od_df) == 0:
        print("  OD数据为空，跳过聚类分析")
        return None

    # 提取上客点坐标
    pickup_points = od_df[["O_lng", "O_lat", "O_time"]].copy()
    pickup_points.columns = ["lng", "lat", "time"]

    print(f"  原始上客点数: {len(pickup_points):,}")

    # 数据量过大时采样
    if len(pickup_points) > CLUSTER_SAMPLE_SIZE:
        pickup_sample = pickup_points.sample(n=CLUSTER_SAMPLE_SIZE, random_state=42)
        print(f"  采样至: {len(pickup_sample):,} 点")
    else:
        pickup_sample = pickup_points

    # DBSCAN聚类
    coords = pickup_sample[["lng", "lat"]].values
    print(f"  执行DBSCAN (eps={DBSCAN_EPS}, min_samples={DBSCAN_MIN_SAMPLES})...")
    db = DBSCAN(eps=DBSCAN_EPS, min_samples=DBSCAN_MIN_SAMPLES, n_jobs=N_JOBS)
    labels = db.fit_predict(coords)

    pickup_sample = pickup_sample.copy()
    pickup_sample["cluster_id"] = labels

    # 统计每个簇
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = (labels == -1).sum()
    print(f"  聚类完成: {n_clusters} 个簇, {n_noise:,} 个噪声点 ({n_noise/len(labels)*100:.1f}%)")

    # 生成簇中心汇总
    cluster_summary = []
    for cid in sorted(set(labels)):
        if cid == -1:
            continue
        cluster_pts = pickup_sample[pickup_sample["cluster_id"] == cid]
        # 取簇的时间中位数作为代表时段
        median_time = cluster_pts["time"].dropna().median()
        cluster_summary.append({
            "lat": round(cluster_pts["lat"].mean(), 6),
            "lng": round(cluster_pts["lng"].mean(), 6),
            "count": len(cluster_pts),
            "time": str(median_time)[:19] if pd.notna(median_time) else "",
        })

    cluster_df = pd.DataFrame(cluster_summary)
    cluster_df = cluster_df.sort_values("count", ascending=False)
    cluster_df.to_csv(HOTSPOT_PATH, index=False, encoding="utf-8-sig")
    print(f"  输出: {HOTSPOT_PATH} ({len(cluster_df)} 个热点)")

    return pickup_sample, cluster_df


def analyze_passenger_time_distribution(od_df=None):
    """
    乘客时间分布分析 - 按每分钟/15分钟/小时统计上客数量

    Args:
        od_df: OD数据DataFrame

    Returns:
        dict: 不同时间窗口的统计结果
    """
    print("\n" + "=" * 60)
    print("[分析3] 乘客时间分布")
    print("=" * 60)

    if od_df is None:
        if not os.path.exists(OD_DATA_PATH):
            print("  OD数据文件不存在，跳过时间分布分析")
            return None
        od_df = pd.read_csv(OD_DATA_PATH, parse_dates=["O_time"])

    if len(od_df) == 0:
        print("  OD数据为空")
        return None

    # 提取上客时间
    o_times = od_df["O_time"].dropna()

    # 按1分钟统计
    by_1min = o_times.dt.floor("1min").value_counts().sort_index()
    df_1min = pd.DataFrame({
        "O_time": by_1min.index.astype(str),
        "count": by_1min.values
    })

    # 按15分钟统计
    by_15min = o_times.dt.floor("15min").value_counts().sort_index()
    df_15min = pd.DataFrame({
        "O_time": by_15min.index.astype(str),
        "count": by_15min.values
    })

    # 按1小时统计
    by_1h = o_times.dt.floor("1H").value_counts().sort_index()
    df_1h = pd.DataFrame({
        "O_time": by_1h.index.astype(str),
        "count": by_1h.values
    })

    # 保存（按15分钟为主）
    df_15min.to_csv(PASSENGER_TIME_DIST_PATH, index=False, encoding="utf-8-sig")
    print(f"  输出(15分钟): {PASSENGER_TIME_DIST_PATH}")
    print(f"  1分钟窗口数: {len(df_1min)}, 15分钟窗口数: {len(df_15min)}, 小时窗口数: {len(df_1h)}")

    return {"1min": df_1min, "15min": df_15min, "1H": df_1h}


def analyze_od_distance_time(od_df=None):
    """
    订单距离-时长分布分析

    Args:
        od_df: OD数据DataFrame

    Returns:
        pd.DataFrame: 按时段的距离-时长统计
    """
    print("\n" + "=" * 60)
    print("[分析4] 订单距离-时长分布")
    print("=" * 60)

    if od_df is None:
        if not os.path.exists(OD_DATA_PATH):
            print("  OD数据文件不存在")
            return None
        od_df = pd.read_csv(OD_DATA_PATH, parse_dates=["O_time"])

    if len(od_df) == 0:
        print("  OD数据为空")
        return None

    # 添加小时和距离分类字段
    od_df = od_df.copy()
    od_df["hour"] = od_df["O_time"].dt.hour
    od_df["minute_of_day"] = od_df["O_time"].dt.hour * 60 + od_df["O_time"].dt.minute

    # 按时段(每小时)统计
    dist_time_stats = od_df.groupby("hour").agg(
        avg_distance_km=("OD_Dis_km", "mean"),
        avg_time_s=("OD_TIME_s", "mean"),
        median_distance_km=("OD_Dis_km", "median"),
        median_time_s=("OD_TIME_s", "median"),
        trip_count=("OD_Dis_km", "count"),
        max_distance_km=("OD_Dis_km", "max"),
        min_distance_km=("OD_Dis_km", "min"),
    ).reset_index()
    dist_time_stats["O_time"] = dist_time_stats["hour"].apply(lambda h: f"{int(h):02d}:00")
    dist_time_stats = dist_time_stats.round(2)

    dist_time_stats.to_csv(OD_DISTANCE_TIME_PATH, index=False, encoding="utf-8-sig")
    print(f"  输出: {OD_DISTANCE_TIME_PATH}")
    print(f"  平均行程距离: {od_df['OD_Dis_km'].mean():.2f} km")
    print(f"  平均行程时长: {od_df['OD_TIME_s'].mean():.0f} 秒")

    return dist_time_stats


def analyze_road_speed(od_df=None):
    """
    道路平均速度分析 - 按时间段计算OD平均速度(距离/时长)

    Args:
        od_df: OD数据DataFrame

    Returns:
        pd.DataFrame: 各时段平均速度
    """
    print("\n" + "=" * 60)
    print("[分析5] 道路平均速度")
    print("=" * 60)

    if od_df is None:
        if not os.path.exists(OD_DATA_PATH):
            print("  OD数据文件不存在")
            return None
        od_df = pd.read_csv(OD_DATA_PATH, parse_dates=["O_time"])

    if len(od_df) == 0:
        print("  OD数据为空")
        return None

    # 计算每个OD对的速度 km/h = 距离(km) / 时间(小时)
    od_df = od_df.copy()
    od_df["speed_kmh"] = od_df["OD_Dis_km"] / (od_df["OD_TIME_s"] / 3600.0)

    # 过滤异常速度（太低或太高）
    valid_mask = (od_df["speed_kmh"] > 1) & (od_df["speed_kmh"] < 120)
    od_valid = od_df[valid_mask]

    # 按小时统计
    od_valid["hour"] = od_valid["O_time"].dt.hour
    speed_stats = od_valid.groupby("hour")["speed_kmh"].agg(["mean", "std", "median", "count"]).reset_index()
    speed_stats.columns = ["hour", "sudu", "std", "median", "count"]
    speed_stats["O_time"] = speed_stats["hour"].apply(lambda h: f"{int(h):02d}:00")
    speed_stats = speed_stats.round(2)

    speed_stats.to_csv(ROAD_SPEED_PATH, index=False, encoding="utf-8-sig")
    print(f"  输出: {ROAD_SPEED_PATH}")
    print(f"  总体平均速度: {od_valid['speed_kmh'].mean():.2f} km/h")

    return speed_stats


def analyze_occupied_vehicles(cleaned_path=None):
    """
    载客车辆数量统计 - 按1分钟窗口统计载客车辆数

    直接从GPS流数据中统计，而非仅从OD数据。

    Args:
        cleaned_path: 清洗后数据路径

    Returns:
        pd.DataFrame: 每1分钟的载客车辆数
    """
    print("\n" + "=" * 60)
    print("[分析6] 载客车辆数量统计（1分钟窗口）")
    print("=" * 60)

    if cleaned_path is None:
        cleaned_path = CLEANED_DATA_PATH

    if not os.path.exists(cleaned_path):
        print("  清洗数据文件不存在")
        return None

    # 分块读取，只取载客状态为1的记录
    time_counts = {}
    reader = pd.read_csv(
        cleaned_path,
        dtype={"vehicle_id": "int32", "occupancy": "int8"},
        parse_dates=["datetime"],
        chunksize=CHUNKSIZE,
    )

    total_chunks = 0
    for chunk in reader:
        total_chunks += 1
        occupied = chunk[chunk["occupancy"] == 1]

        if len(occupied) == 0:
            continue

        # 1分钟窗口
        occupied["time_bin"] = occupied["datetime"].dt.floor("1min")
        counts = occupied.groupby("time_bin")["vehicle_id"].nunique()

        for t, c in counts.items():
            time_counts[t] = time_counts.get(t, 0) + c

        if total_chunks % 20 == 0:
            print(f"  已处理 {total_chunks} 个chunk...")

    if not time_counts:
        print("  无载客记录")
        return None

    occ_df = pd.DataFrame([
        {"TIME": str(k), "number": v}
        for k, v in sorted(time_counts.items())
    ])
    occ_df.to_csv(OCCUPIED_VEHICLE_PATH, index=False, encoding="utf-8-sig")
    print(f"  输出: {OCCUPIED_VEHICLE_PATH} ({len(occ_df)} 个时间窗口)")
    print(f"  平均每分钟载客车辆数: {occ_df['number'].mean():.1f}")

    return occ_df


def classify_trip_distance(od_df=None):
    """
    出行距离分类 - 短途(<4km)、中途(4-8km)、长途(>8km)

    Args:
        od_df: OD数据DataFrame

    Returns:
        pd.DataFrame: 按天统计的各类行程数量
    """
    print("\n" + "=" * 60)
    print("[分析7] 出行距离分类")
    print("=" * 60)

    if od_df is None:
        if not os.path.exists(OD_DATA_PATH):
            print("  OD数据文件不存在")
            return None
        od_df = pd.read_csv(OD_DATA_PATH, parse_dates=["O_time", "D_time"])

    if len(od_df) == 0:
        print("  OD数据为空")
        return None

    from config import SHORT_TRIP_THRESHOLD, MEDIUM_TRIP_THRESHOLD

    # 按距离分类
    od_df = od_df.copy()
    od_df["trip_class"] = od_df["OD_Dis_km"].apply(
        lambda d: "near" if d < SHORT_TRIP_THRESHOLD
        else ("middle" if d < MEDIUM_TRIP_THRESHOLD else "far")
    )

    # 按天分组
    od_df["day"] = od_df["O_time"].dt.date.astype(str)

    # 透视表
    trip_class = od_df.groupby(["day", "trip_class"]).size().unstack(fill_value=0)

    # 确保三列都存在
    for col in ["near", "middle", "far"]:
        if col not in trip_class.columns:
            trip_class[col] = 0

    trip_class = trip_class[["near", "middle", "far"]].reset_index()

    # 转换day为编号
    trip_class["day"] = range(1, len(trip_class) + 1)
    # 确保day是int
    trip_class["day"] = trip_class["day"].astype(int)
    trip_class["near"] = trip_class["near"].astype(int)
    trip_class["middle"] = trip_class["middle"].astype(int)
    trip_class["far"] = trip_class["far"].astype(int)

    trip_class.to_csv(TRIP_DISTANCE_CLASS_PATH, index=False, encoding="utf-8-sig")
    print(f"  输出: {TRIP_DISTANCE_CLASS_PATH}")
    print(f"  短途(<{SHORT_TRIP_THRESHOLD}km): {trip_class['near'].sum():,}")
    print(f"  中途({SHORT_TRIP_THRESHOLD}-{MEDIUM_TRIP_THRESHOLD}km): {trip_class['middle'].sum():,}")
    print(f"  长途(>{MEDIUM_TRIP_THRESHOLD}km): {trip_class['far'].sum():,}")

    return trip_class


def run_all_analysis():
    """
    运行全部数据分析（完整流程）

    Returns:
        dict: 所有分析结果
    """
    ensure_dirs()

    results = {}

    # 1. OD数据提取
    od_df = extract_od_data()
    results["od_data"] = od_df

    # 2-5, 7 都依赖OD数据
    if od_df is not None and len(od_df) > 0:
        results["hotspot"] = cluster_pickup_hotspots(od_df)
        results["time_dist"] = analyze_passenger_time_distribution(od_df)
        results["dist_time"] = analyze_od_distance_time(od_df)
        results["road_speed"] = analyze_road_speed(od_df)
        results["trip_class"] = classify_trip_distance(od_df)

    # 6. 载客车辆统计（依赖清洗数据）
    results["occupied"] = analyze_occupied_vehicles()

    print("\n" + "=" * 60)
    print("全部数据分析完成!")
    print("=" * 60)

    return results


if __name__ == "__main__":
    run_all_analysis()
