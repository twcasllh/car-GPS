# -*- coding: utf-8 -*-
"""
为前端生成JSON数据文件
从清洗后的数据和分析结果中提取前端所需数据
"""
import os
import json
import numpy as np
import pandas as pd
from collections import defaultdict

from config import (
    CLEANED_DATA_PATH, OD_DATA_PATH, HOTSPOT_PATH,
    PASSENGER_TIME_DIST_PATH, ROAD_SPEED_PATH,
    OCCUPIED_VEHICLE_PATH, TRIP_DISTANCE_CLASS_PATH,
    OD_DISTANCE_TIME_PATH,
    FIGURES_DIR, ANALYSIS_DIR, ensure_dirs,
)


FRONTEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "frontend")
DATA_JS_DIR = os.path.join(FRONTEND_DIR, "data")
os.makedirs(DATA_JS_DIR, exist_ok=True)
ensure_dirs()


def json_dump(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
    size_kb = os.path.getsize(path) / 1024
    print(f"  生成: {os.path.basename(path)} ({size_kb:.1f} KB)")


def export_trajectory_samples(n_vehicles=12, max_points_per_vehicle=3000):
    """
    从清洗数据中抽取样本车辆轨迹
    输出车辆列表，每辆车含points（按时间排序的GPS点）和orders（上下客信息）
    """
    print("\n[1/6] 导出轨迹样本数据...")

    if not os.path.exists(CLEANED_DATA_PATH):
        print("  清洗数据不存在，跳过")
        return

    # 随机选一些车辆
    reader = pd.read_csv(
        CLEANED_DATA_PATH,
        dtype={"vehicle_id": "int32", "occupancy": "int8"},
        parse_dates=["datetime"],
        chunksize=500000,
    )

    # 第一遍：收集所有车辆ID
    all_vids = set()
    for chunk in reader:
        all_vids.update(chunk["vehicle_id"].unique())
        if len(all_vids) > 500:
            break

    # 随机选择车辆
    sample_vids = np.random.choice(
        list(all_vids),
        size=min(n_vehicles, len(all_vids)),
        replace=False
    )

    # 第二遍：提取选中车辆的数据
    vehicles_data = {}
    reader = pd.read_csv(
        CLEANED_DATA_PATH,
        dtype={"vehicle_id": "int32", "occupancy": "int8"},
        parse_dates=["datetime"],
        chunksize=500000,
    )
    for chunk in reader:
        for vid in sample_vids:
            if vid in vehicles_data and len(vehicles_data[vid]) >= max_points_per_vehicle:
                continue
            veh_chunk = chunk[chunk["vehicle_id"] == int(vid)]
            if len(veh_chunk) > 0:
                if vid not in vehicles_data:
                    vehicles_data[vid] = []
                vehicles_data[vid].append(veh_chunk)
        if all(vid in vehicles_data and len(vehicles_data[vid]) >= max_points_per_vehicle
               for vid in sample_vids):
            break

    # 处理每辆车的数据
    output_vehicles = []
    for vid in sample_vids:
        if vid not in vehicles_data:
            continue
        df = pd.concat(vehicles_data[vid], ignore_index=True)
        df = df.sort_values("datetime").head(max_points_per_vehicle)

        # GPS点: [时间字符串, 经度, 纬度, 载客状态, 速度]
        points = []
        for _, row in df.iterrows():
            points.append([
                row["datetime"].strftime("%Y-%m-%d %H:%M:%S") if hasattr(row["datetime"], "strftime")
                else str(row["datetime"]),
                round(row["longitude"], 6),
                round(row["latitude"], 6),
                int(row["occupancy"]),
                round(row["speed"], 1),
            ])

        if len(points) < 5:
            continue

        # 提取上下客信息（状态变化点）
        orders = []
        occ = df["occupancy"].values
        for i in range(1, len(occ)):
            if occ[i - 1] == 0 and occ[i] == 1:
                t = df["datetime"].iloc[i]
                orders.append({
                    "type": "pickup",
                    "time": str(t)[:19] if hasattr(t, "strftime") else str(t)[:19],
                    "lat": round(float(df["latitude"].iloc[i]), 6),
                    "lon": round(float(df["longitude"].iloc[i]), 6),
                })
            elif occ[i - 1] == 1 and occ[i] == 0:
                t = df["datetime"].iloc[i]
                orders.append({
                    "type": "dropoff",
                    "time": str(t)[:19] if hasattr(t, "strftime") else str(t)[:19],
                    "lat": round(float(df["latitude"].iloc[i]), 6),
                    "lon": round(float(df["longitude"].iloc[i]), 6),
                })

        output_vehicles.append({
            "id": int(vid),
            "points": points,
            "orders": orders,
            "point_count": len(points),
            "order_count": len(orders),
        })

    # 同时单独保存一个用于轨迹查看器的文件（与原repo兼容格式）
    traj_data = {"vehicles": output_vehicles}
    json_dump(traj_data, os.path.join(DATA_JS_DIR, "trajectory_samples.json"))

    # 另外保存一个精简版用于地图展示
    map_vehicles = []
    for v in output_vehicles:
        map_vehicles.append({
            "id": v["id"],
            "points": v["points"][:500],  # 最多500点用于地图展示
            "order_count": v["order_count"],
            "point_count": v["point_count"],
        })
    json_dump({"vehicles": map_vehicles}, os.path.join(DATA_JS_DIR, "trajectory_map.json"))

    return output_vehicles


def export_hotspot_data():
    """
    导出热点数据 —— 按小时划分，每个时段独立计算上客点网格密度
    24个时段 + 1个"全部"汇总，每个时段取Top100高密度网格
    """
    print("\n[2/6] 导出热力数据（按小时分组）...")
    if not os.path.exists(OD_DATA_PATH):
        print("  OD数据不存在，跳过")
        return

    od_df = pd.read_csv(OD_DATA_PATH, parse_dates=["O_time"])
    od_df["hour"] = od_df["O_time"].dt.hour

    # 网格精度
    grid = 0.005  # 约500m
    od_df["g_lat"] = (od_df["O_lat"] / grid).round() * grid
    od_df["g_lng"] = (od_df["O_lng"] / grid).round() * grid

    result = {"all": [], "by_hour": {}}

    # 全部时段汇总
    all_counts = od_df.groupby(["g_lat", "g_lng"]).size().reset_index(name="count")
    all_counts = all_counts.sort_values("count", ascending=False).head(150)
    max_all = all_counts["count"].max()
    for _, row in all_counts.iterrows():
        result["all"].append({
            "lat": round(float(row["g_lat"]), 4),
            "lng": round(float(row["g_lng"]), 4),
            "count": int(row["count"]),
            "norm": round(row["count"] / max_all, 4),
        })

    # 按小时分组
    for hour in range(24):
        hour_data = od_df[od_df["hour"] == hour]
        if len(hour_data) == 0:
            result["by_hour"][str(hour)] = []
            continue
        counts = hour_data.groupby(["g_lat", "g_lng"]).size().reset_index(name="count")
        counts = counts.sort_values("count", ascending=False).head(100)
        if len(counts) == 0:
            result["by_hour"][str(hour)] = []
            continue
        max_h = counts["count"].max()
        items = []
        for _, row in counts.iterrows():
            items.append({
                "lat": round(float(row["g_lat"]), 4),
                "lng": round(float(row["g_lng"]), 4),
                "count": int(row["count"]),
                "norm": round(row["count"] / max_h, 4),
            })
        result["by_hour"][str(hour)] = items

    json_dump(result, os.path.join(DATA_JS_DIR, "hotspots.json"))
    total_grids = sum(len(v) for v in result["by_hour"].values())
    print(f"  全部: {len(result['all'])} 个网格, 24小时合计: {total_grids} 个网格")
    return result


def export_flow_data(top_n=1500):
    """导出OD流向数据"""
    print("\n[3/6] 导出OD流向数据...")
    if not os.path.exists(OD_DATA_PATH):
        print("  OD数据不存在，跳过")
        return

    df = pd.read_csv(OD_DATA_PATH)

    # 网格化OD对
    grid_size = 0.015
    df["s_lat"] = (df["O_lat"] / grid_size).round() * grid_size
    df["s_lng"] = (df["O_lng"] / grid_size).round() * grid_size
    df["e_lat"] = (df["D_lat"] / grid_size).round() * grid_size
    df["e_lng"] = (df["D_lng"] / grid_size).round() * grid_size

    # 统计网格间OD数量
    flows = df.groupby(["s_lat", "s_lng", "e_lat", "e_lng"]).size().reset_index(name="count")
    flows = flows.sort_values("count", ascending=False).head(top_n)

    max_c = flows["count"].max()
    min_c = flows["count"].min()

    flow_list = []
    for _, row in flows.iterrows():
        c = int(row["count"])
        # 对数尺度 + 幂次拉伸，让高流量线条红色更突出
        # 使用 sqrt(log) 使得中高流量区分布更均匀
        log_c = np.log(c - min_c + 1)
        log_max = np.log(max_c - min_c + 1)
        w = np.sqrt(log_c / log_max)  # sqrt使w偏大，红色更多
        flow_list.append({
            "s": [round(float(row["s_lat"]), 4), round(float(row["s_lng"]), 4)],
            "e": [round(float(row["e_lat"]), 4), round(float(row["e_lng"]), 4)],
            "c": c,
            "w": round(w, 4),
        })

    json_dump(flow_list, os.path.join(DATA_JS_DIR, "od_flows.json"))
    return flow_list


def export_time_distribution():
    """导出时间分布数据"""
    print("\n[4/6] 导出时间分布数据...")
    result = {"by_hour": [], "by_15min": []}

    if os.path.exists(PASSENGER_TIME_DIST_PATH):
        df = pd.read_csv(PASSENGER_TIME_DIST_PATH)
        result["by_15min"] = [
            {"time": str(row["O_time"]), "count": int(row["count"])}
            for _, row in df.iterrows()
        ]

    if os.path.exists(OD_DATA_PATH):
        od_df = pd.read_csv(OD_DATA_PATH, parse_dates=["O_time"])
        od_df["hour"] = od_df["O_time"].dt.hour
        hourly = od_df.groupby("hour").size().reset_index(name="count")
        result["by_hour"] = [
            {"hour": int(row["hour"]), "count": int(row["count"])}
            for _, row in hourly.iterrows()
        ]

    json_dump(result, os.path.join(DATA_JS_DIR, "time_distribution.json"))
    return result


def export_speed_data():
    """导出道路速度数据"""
    print("\n[5/6] 导出速度数据...")
    if not os.path.exists(ROAD_SPEED_PATH):
        print("  速度数据不存在，跳过")
        return

    df = pd.read_csv(ROAD_SPEED_PATH)
    speeds = []
    for _, row in df.iterrows():
        speeds.append({
            "hour": int(row["hour"]),
            "speed": float(row["sudu"]),
        })
    json_dump(speeds, os.path.join(DATA_JS_DIR, "road_speeds.json"))
    return speeds


def export_summary_stats():
    """导出汇总统计"""
    print("\n[6/6] 导出汇总统计...")
    stats = {
        "total_rows": 46927855,
        "cleaned_rows": 39043098,
        "od_pairs": 515734,
        "avg_distance_km": 4.70,
        "avg_duration_s": 819,
        "avg_speed_kmh": 20.24,
        "hotspot_clusters": 50,
        "trip_classes": {"near": 324588, "middle": 108024, "far": 83122},
    }

    if os.path.exists(TRIP_DISTANCE_CLASS_PATH):
        df = pd.read_csv(TRIP_DISTANCE_CLASS_PATH)
        stats["trip_classes"] = {
            "near": int(df["near"].sum()),
            "middle": int(df["middle"].sum()),
            "far": int(df["far"].sum()),
        }

    if os.path.exists(OCCUPIED_VEHICLE_PATH):
        occ_df = pd.read_csv(OCCUPIED_VEHICLE_PATH)
        stats["avg_occupied_per_min"] = round(float(occ_df["number"].mean()), 1)
        stats["peak_occupied"] = int(occ_df["number"].max())
        stats["peak_time"] = str(occ_df.loc[occ_df["number"].idxmax(), "TIME"])

    json_dump(stats, os.path.join(DATA_JS_DIR, "summary_stats.json"))
    return stats


def run_all():
    """导出全部前端数据"""
    print("=" * 60)
    print("前端数据导出 - 开始")
    print("=" * 60)

    os.makedirs(DATA_JS_DIR, exist_ok=True)

    export_trajectory_samples()
    export_hotspot_data()
    export_flow_data()
    export_time_distribution()
    export_speed_data()
    export_summary_stats()

    print(f"\n全部数据已导出到: {DATA_JS_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    run_all()
