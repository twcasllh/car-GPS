# -*- coding: utf-8 -*-
"""
出租车GPS数据处理系统 - 可视化模块

功能:
  1. 车辆轨迹图 - 指定车辆ID和时间范围的GPS轨迹
  2. 动态热力图 - 上客点密度热力图（15分钟间隔）
  3. 载客车辆数量变化图 - 折线图
  4. 出行距离分类饼图 - 短/中/长途占比
  5. 道路速度折线图 - 各时段平均速度
"""
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # 非GUI后端，支持在无显示器环境运行
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from config import (
    CLEANED_DATA_PATH,
    OD_DATA_PATH, HOTSPOT_PATH,
    PASSENGER_TIME_DIST_PATH, OD_DISTANCE_TIME_PATH,
    ROAD_SPEED_PATH, OCCUPIED_VEHICLE_PATH,
    TRIP_DISTANCE_CLASS_PATH,
    FIGURES_DIR, ensure_dirs,
)

# 设置中文字体
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
warnings.filterwarnings("ignore")

# 尝试导入folium（可选，用于交互式地图）
try:
    import folium
    from folium.plugins import HeatMap, HeatMapWithTime
    FOLIUM_AVAILABLE = True
except ImportError:
    FOLIUM_AVAILABLE = False
    print("  [警告] folium未安装，热力图功能将跳过。安装: pip install folium")


def plot_vehicle_trajectory(vehicle_id, start_time=None, end_time=None):
    """
    绘制指定车辆的GPS轨迹

    Args:
        vehicle_id: 车辆ID
        start_time: 起始时间（可选）
        end_time: 结束时间（可选）

    Returns:
        str: 图片路径
    """
    ensure_dirs()
    print(f"\n[可视化1] 车辆 {vehicle_id} 轨迹图")

    if not os.path.exists(CLEANED_DATA_PATH):
        print("  清洗数据不存在")
        return None

    # 仅读取指定车辆的数据
    chunks = []
    reader = pd.read_csv(
        CLEANED_DATA_PATH,
        dtype={"vehicle_id": "int32"},
        parse_dates=["datetime"],
        chunksize=500000,
    )
    for chunk in reader:
        veh_data = chunk[chunk["vehicle_id"] == int(vehicle_id)]
        if len(veh_data) > 0:
            chunks.append(veh_data)
            if len(chunks) > 20:
                break

    if not chunks:
        print(f"  未找到车辆 {vehicle_id} 的数据")
        return None

    df = pd.concat(chunks, ignore_index=True)
    df = df.sort_values("datetime")

    if start_time:
        df = df[df["datetime"] >= pd.Timestamp(start_time)]
    if end_time:
        df = df[df["datetime"] <= pd.Timestamp(end_time)]

    if len(df) == 0:
        print("  指定时间范围内无数据")
        return None

    # 按载客状态分色
    occupied = df[df["occupancy"] == 1]
    empty = df[df["occupancy"] == 0]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # 子图1: 轨迹地图
    ax1.scatter(empty["longitude"], empty["latitude"],
                c="blue", s=5, alpha=0.5, label="空车")
    ax1.scatter(occupied["longitude"], occupied["latitude"],
                c="red", s=5, alpha=0.5, label="载客")
    # 标注起止点
    ax1.scatter(df["longitude"].iloc[0], df["latitude"].iloc[0],
                c="green", s=100, marker="*", label="起点", zorder=5)
    ax1.scatter(df["longitude"].iloc[-1], df["latitude"].iloc[-1],
                c="orange", s=100, marker="*", label="终点", zorder=5)
    ax1.set_xlabel("经度")
    ax1.set_ylabel("纬度")
    ax1.set_title(f"车辆 {vehicle_id} GPS轨迹")
    ax1.legend(loc="best")
    ax1.grid(True, alpha=0.3)

    # 子图2: 速度-时间曲线
    ax2.plot(df["datetime"], df["speed"], linewidth=0.8, color="steelblue")
    ax2.set_xlabel("时间")
    ax2.set_ylabel("速度 (km/h)")
    ax2.set_title(f"车辆 {vehicle_id} 速度变化")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, f"trajectory_{vehicle_id}.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  输出: {out_path}")
    return out_path


def plot_heatmap(time_interval="15min"):
    """
    生成上客点热力图

    如果folium可用：生成带时间轴的交互式HTML热力图
    否则：生成静态散点密度图

    Args:
        time_interval: 时间间隔

    Returns:
        str: 图片/HTML路径
    """
    ensure_dirs()
    print(f"\n[可视化2] 上客点热力图 ({time_interval})")

    if not os.path.exists(OD_DATA_PATH):
        print("  OD数据不存在")
        return None

    od_df = pd.read_csv(OD_DATA_PATH, parse_dates=["O_time"])

    if len(od_df) == 0:
        print("  OD数据为空")
        return None

    # 提取O点坐标
    od_df["time_bin"] = od_df["O_time"].dt.floor(time_interval)
    time_bins = sorted(od_df["time_bin"].unique())

    if FOLIUM_AVAILABLE and len(time_bins) > 1:
        # 交互式热力图
        center_lat = od_df["O_lat"].mean()
        center_lng = od_df["O_lng"].mean()
        m = folium.Map(location=[center_lat, center_lng], zoom_start=12)

        # 准备带时间轴的热力图数据
        heat_data = []
        time_index = []
        for tb in time_bins:
            points = od_df[od_df["time_bin"] == tb][["O_lat", "O_lng"]].values.tolist()
            heat_data.append(points)
            time_index.append(str(tb)[:19])

        HeatMapWithTime(heat_data, index=time_index, radius=10, auto_play=True).add_to(m)

        out_path = os.path.join(FIGURES_DIR, "heatmap_pickup.html")
        m.save(out_path)
        print(f"  输出: {out_path}")

    else:
        # 静态热力图
        fig, ax = plt.subplots(figsize=(10, 8))
        hb = ax.hexbin(od_df["O_lng"], od_df["O_lat"],
                       gridsize=50, cmap="YlOrRd", mincnt=1, alpha=0.8)
        plt.colorbar(hb, ax=ax, label="上客数量")
        ax.set_xlabel("经度")
        ax.set_ylabel("纬度")
        ax.set_title("上客点密度分布（Hexbin图）")
        ax.grid(True, alpha=0.3)

        out_path = os.path.join(FIGURES_DIR, "heatmap_pickup.png")
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  输出: {out_path}")

    return out_path


def plot_occupied_vehicle_count():
    """载客车辆数量变化折线图"""
    ensure_dirs()
    print(f"\n[可视化3] 载客车辆数量变化图")

    if not os.path.exists(OCCUPIED_VEHICLE_PATH):
        print("  载客车辆数据不存在")
        return None

    df = pd.read_csv(OCCUPIED_VEHICLE_PATH)
    if len(df) == 0:
        print("  数据为空")
        return None

    df["time"] = pd.to_datetime(df["TIME"])

    fig, ax = plt.subplots(figsize=(14, 5))
    ax.plot(df["TIME"], df["number"], linewidth=0.5, color="steelblue", alpha=0.8)
    ax.set_xlabel("时间")
    ax.set_ylabel("载客车辆数")
    ax.set_title("载客车辆数量变化（1分钟窗口）")
    ax.grid(True, alpha=0.3)

    # 不显示过多x轴标签
    step = max(1, len(df) // 20)
    ax.set_xticks(range(0, len(df), step))
    ax.set_xticklabels(df["TIME"].iloc[::step], rotation=45, ha="right", fontsize=7)

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "occupied_vehicle_count.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  输出: {out_path}")
    return out_path


def plot_trip_distance_pie():
    """出行距离分类饼图"""
    ensure_dirs()
    print(f"\n[可视化4] 出行距离分类饼图")

    if not os.path.exists(TRIP_DISTANCE_CLASS_PATH):
        print("  距离分类数据不存在")
        return None

    df = pd.read_csv(TRIP_DISTANCE_CLASS_PATH)
    if len(df) == 0:
        print("  数据为空")
        return None

    totals = df[["near", "middle", "far"]].sum()
    labels = ["短途 (<4km)", "中途 (4-8km)", "长途 (>8km)"]
    colors = ["#66b3ff", "#ffcc99", "#ff9999"]

    fig, ax = plt.subplots(figsize=(8, 6))
    wedges, texts, autotexts = ax.pie(
        totals.values, labels=labels, colors=colors,
        autopct="%1.1f%%", startangle=90,
        explode=(0.02, 0.02, 0.02)
    )
    for t in autotexts:
        t.set_fontsize(12)
    ax.set_title("出行距离分布")

    out_path = os.path.join(FIGURES_DIR, "trip_distance_pie.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  输出: {out_path}")
    return out_path


def plot_road_speed():
    """道路速度折线图"""
    ensure_dirs()
    print(f"\n[可视化5] 道路平均速度")

    if not os.path.exists(ROAD_SPEED_PATH):
        print("  道路速度数据不存在")
        return None

    df = pd.read_csv(ROAD_SPEED_PATH)
    if len(df) == 0:
        print("  数据为空")
        return None

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(df["hour"], df["sudu"], marker="o", linewidth=2, color="coral", label="平均速度")
    if "median" in df.columns:
        ax.plot(df["hour"], df["median"], marker="s", linewidth=1.5, color="steelblue",
                linestyle="--", label="中位数速度")
    ax.set_xlabel("小时")
    ax.set_ylabel("速度 (km/h)")
    ax.set_title("各时段道路平均速度")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(range(0, 24))

    out_path = os.path.join(FIGURES_DIR, "road_speed.png")
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  输出: {out_path}")
    return out_path


def run_all_visualization():
    """运行全部可视化"""
    ensure_dirs()
    results = {}

    results["trajectory_demo"] = plot_vehicle_trajectory(22223)  # 示例车辆
    results["heatmap"] = plot_heatmap()
    results["occupied"] = plot_occupied_vehicle_count()
    results["pie"] = plot_trip_distance_pie()
    results["speed"] = plot_road_speed()

    print("\n全部可视化完成! 输出目录: " + FIGURES_DIR)
    return results


if __name__ == "__main__":
    run_all_visualization()
