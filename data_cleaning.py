# -*- coding: utf-8 -*-
"""
出租车GPS数据处理系统 - 数据清洗模块

功能:
  1. 时间戳转换：字符串 → datetime
  2. 删除重复记录
  3. 删除异常数据：
     - 经纬度超出有效范围
     - 速度始终为0的车辆
     - 平均速度 > 120km/h 的车辆
     - 载客状态全程不变的车辆
     - 关键字段缺失的记录

处理策略（针对46M行大数据）：
  Pass 1: 逐块读取 → 基础过滤 → 累积车辆统计数据 → 写入中间CSV文件
  Pass 2: 根据车辆统计筛选异常车辆 → 过滤 → 日期推断 → 写入最终CSV
"""
import os
import gc
import shutil
from collections import defaultdict
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from config import (
    RAW_DATA_PATH, CLEANED_DATA_PATH, CLEANED_DIR,
    CSV_COLUMNS, CSV_DTYPES, CHUNKSIZE,
    BASE_DATE, LON_MIN, LON_MAX, LAT_MIN, LAT_MAX,
    MAX_SPEED_KMH, ensure_dirs,
)
from utils import parse_time_str


# 中间文件目录
TEMP_CHUNKS_DIR = os.path.join(CLEANED_DIR, "temp_chunks")
VEHICLE_STATS_PATH = os.path.join(CLEANED_DIR, "vehicle_stats.csv")


def run_cleaning():
    """
    执行完整数据清洗流程

    Returns:
        pd.DataFrame: 清洗后的数据预览（前1000行）
    """
    ensure_dirs()
    os.makedirs(TEMP_CHUNKS_DIR, exist_ok=True)

    print("=" * 60)
    print("数据清洗模块 - 开始执行")
    print("=" * 60)

    # ---- Pass 1: 逐块基础清洗 + 累积车辆统计 ----
    print("\n[Pass 1] 逐块基础清洗...")
    vehicle_stats = defaultdict(lambda: {
        "record_count": 0,
        "total_speed": 0.0,
        "max_speed": 0.0,
        "speed_zero_count": 0,
        "occupancy_has_0": False,
        "occupancy_has_1": False,
    })
    total_rows, kept_rows, dup_removed, missing_removed = 0, 0, 0, 0
    coord_removed, speed_removed = 0, 0
    chunk_idx = 0
    seen_hashes = set()

    # 统计总行数
    print("  正在统计总行数...")
    with open(RAW_DATA_PATH, "r", encoding="utf-8", errors="ignore") as f:
        total_lines = sum(1 for _ in f)
    print(f"  总行数: {total_lines:,}")
    total_chunks = (total_lines + CHUNKSIZE - 1) // CHUNKSIZE

    reader = pd.read_csv(
        RAW_DATA_PATH,
        names=CSV_COLUMNS,
        dtype=CSV_DTYPES,
        chunksize=CHUNKSIZE,
        on_bad_lines="skip",
    )

    for chunk in reader:
        chunk_idx += 1
        total_rows += len(chunk)

        # --- 1. 去除关键字段缺失 ---
        before = len(chunk)
        chunk = chunk.dropna(subset=["vehicle_id", "time_str", "longitude", "latitude", "occupancy"])
        missing_removed += before - len(chunk)

        # --- 2. 坐标范围过滤 ---
        before = len(chunk)
        chunk = chunk[
            (chunk["longitude"] >= LON_MIN) & (chunk["longitude"] <= LON_MAX) &
            (chunk["latitude"] >= LAT_MIN) & (chunk["latitude"] <= LAT_MAX)
        ]
        coord_removed += before - len(chunk)

        # --- 3. 瞬时速度过滤 ---
        before = len(chunk)
        chunk = chunk[chunk["speed"] <= MAX_SPEED_KMH]
        speed_removed += before - len(chunk)

        if len(chunk) == 0:
            continue

        # --- 4. 解析时间 ---
        chunk["datetime"] = chunk["time_str"].apply(parse_time_str)
        chunk = chunk.dropna(subset=["datetime"])

        # --- 5. 行级去重（跨chunk） ---
        before = len(chunk)
        hash_series = (
            chunk["vehicle_id"].astype(str) + "_" +
            chunk["time_str"] + "_" +
            chunk["longitude"].round(6).astype(str) + "_" +
            chunk["latitude"].round(6).astype(str) + "_" +
            chunk["occupancy"].astype(str) + "_" +
            chunk["speed"].round(1).astype(str)
        )
        mask = ~hash_series.isin(seen_hashes)
        chunk = chunk[mask]
        seen_hashes.update(hash_series[mask].values)
        dup_removed += before - len(chunk)

        if len(chunk) == 0:
            continue

        # --- 6. 累积车辆统计 ---
        for vid, group in chunk.groupby("vehicle_id"):
            stats = vehicle_stats[vid]
            stats["record_count"] += len(group)
            stats["total_speed"] += group["speed"].sum()
            stats["max_speed"] = max(stats["max_speed"], group["speed"].max())
            stats["speed_zero_count"] += (group["speed"] == 0).sum()
            if not stats["occupancy_has_0"] and (group["occupancy"] == 0).any():
                stats["occupancy_has_0"] = True
            if not stats["occupancy_has_1"] and (group["occupancy"] == 1).any():
                stats["occupancy_has_1"] = True

        # --- 7. 写入中间CSV文件 ---
        chunk_out = chunk[["vehicle_id", "time_str", "longitude", "latitude", "occupancy", "speed", "datetime"]]
        out_path = os.path.join(TEMP_CHUNKS_DIR, f"chunk_{chunk_idx:06d}.csv")
        chunk_out.to_csv(out_path, index=False, encoding="utf-8-sig")
        kept_rows += len(chunk)

        # 进度
        if chunk_idx % 10 == 0 or chunk_idx == 1:
            pct = chunk_idx * 100.0 / total_chunks
            print(f"  [Pass 1] {chunk_idx}/{total_chunks} chunks ({pct:.1f}%), 保留 {kept_rows:,} 行...")

    print(f"\n  Pass 1 完成!")
    print(f"    总输入行数: {total_rows:,}")
    print(f"    缺失字段删除: {missing_removed:,}")
    print(f"    坐标越界删除: {coord_removed:,}")
    print(f"    超速记录删除: {speed_removed:,}")
    print(f"    重复记录删除: {dup_removed:,}")
    print(f"    保留行数: {kept_rows:,}")

    # 清理hashes集合释放内存
    del seen_hashes
    gc.collect()

    # ---- 分析车辆统计，确定异常车辆 ----
    print("\n[分析] 确定异常车辆...")
    bad_vehicles = set()

    stats_rows = []
    for vid, s in vehicle_stats.items():
        cnt = s["record_count"]
        avg_speed = s["total_speed"] / cnt if cnt > 0 else 0
        # 全程不变：只有0没有1 或 只有1没有0
        occ_always_0 = s["occupancy_has_0"] and not s["occupancy_has_1"]
        occ_always_1 = s["occupancy_has_1"] and not s["occupancy_has_0"]
        stats_rows.append({
            "vehicle_id": vid,
            "record_count": cnt,
            "avg_speed": avg_speed,
            "max_speed": s["max_speed"],
            "zero_speed_ratio": s["speed_zero_count"] / cnt if cnt > 0 else 0,
            "occupancy_always_0": occ_always_0,
            "occupancy_always_1": occ_always_1,
        })

    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(VEHICLE_STATS_PATH, index=False, encoding="utf-8-sig")
    print(f"  总车辆数: {len(stats_df):,}")

    # 速度始终为0的车辆
    speed_zero_veh = stats_df[stats_df["zero_speed_ratio"] >= 0.99]["vehicle_id"].tolist()
    bad_vehicles.update(speed_zero_veh)
    print(f"  速度始终为0的车辆: {len(speed_zero_veh)}")

    # 平均速度 > 120km/h 的车辆
    speed_high_veh = stats_df[stats_df["avg_speed"] > MAX_SPEED_KMH]["vehicle_id"].tolist()
    bad_vehicles.update(speed_high_veh)
    print(f"  平均速度>{MAX_SPEED_KMH}km/h的车辆: {len(speed_high_veh)}")

    # 载客状态全程不变
    occ_unchanged = stats_df[
        stats_df["occupancy_always_0"] | stats_df["occupancy_always_1"]
    ]["vehicle_id"].tolist()
    bad_vehicles.update(occ_unchanged)
    print(f"  载客状态全程不变的车辆: {len(occ_unchanged)}")

    print(f"  总异常车辆数（去重后）: {len(bad_vehicles)}")

    # 释放车辆统计内存
    del vehicle_stats
    gc.collect()

    # ---- Pass 2: 过滤异常车辆，推断日期，写入最终文件 ----
    print("\n[Pass 2] 过滤异常车辆并推断日期...")
    chunk_files = sorted([
        os.path.join(TEMP_CHUNKS_DIR, f)
        for f in os.listdir(TEMP_CHUNKS_DIR)
        if f.endswith(".csv")
    ])

    final_rows = 0
    first_chunk = True
    total_cf = len(chunk_files)

    for i, cf in enumerate(chunk_files):
        chunk = pd.read_csv(cf, parse_dates=["datetime"], encoding="utf-8-sig")

        # 过滤异常车辆
        chunk = chunk[~chunk["vehicle_id"].isin(bad_vehicles)]

        if len(chunk) == 0:
            continue

        # 按车辆+时间排序，推断日期
        chunk = chunk.sort_values(["vehicle_id", "datetime"])

        # 推断日期
        base = datetime.strptime(BASE_DATE, "%Y-%m-%d")
        for vid, group in chunk.groupby("vehicle_id", sort=False):
            group = group.sort_values("datetime")
            day_offset = 0
            prev_seconds = -1
            new_dates = []
            for _, row in group.iterrows():
                curr_seconds = row["datetime"].hour * 3600 + row["datetime"].minute * 60 + row["datetime"].second
                if prev_seconds >= 0 and curr_seconds < prev_seconds:
                    day_offset += 1
                prev_seconds = curr_seconds
                new_dt = base + timedelta(days=day_offset)
                new_dt = new_dt.replace(
                    hour=row["datetime"].hour,
                    minute=row["datetime"].minute,
                    second=row["datetime"].second
                )
                new_dates.append(new_dt)
            chunk.loc[group.index, "datetime"] = new_dates

        # 写入最终CSV
        write_mode = "w" if first_chunk else "a"
        header = first_chunk
        chunk_out = chunk[["vehicle_id", "datetime", "longitude", "latitude", "occupancy", "speed"]]
        chunk_out.to_csv(CLEANED_DATA_PATH, mode=write_mode, header=header, index=False, encoding="utf-8-sig")
        first_chunk = False
        final_rows += len(chunk)

        if (i + 1) % 10 == 0 or i == 0:
            pct = (i + 1) * 100.0 / total_cf
            print(f"  [Pass 2] {i+1}/{total_cf} ({pct:.1f}%), 已写入 {final_rows:,} 行...")

    print(f"\n  Pass 2 完成! 最终保留 {final_rows:,} 行")

    # ---- 清理临时文件 ----
    print("\n[清理] 删除临时文件...")
    shutil.rmtree(TEMP_CHUNKS_DIR, ignore_errors=True)
    print("  临时文件已清理.")

    # ---- 汇总 ----
    print("\n" + "=" * 60)
    print("数据清洗完成!")
    print(f"  原始行数: {total_rows:,}")
    print(f"  清洗后行数: {final_rows:,}")
    print(f"  删除率: {(1 - final_rows/total_rows)*100:.2f}%")
    print(f"  输出文件: {CLEANED_DATA_PATH}")
    print("=" * 60)

    # 返回预览
    preview = pd.read_csv(CLEANED_DATA_PATH, nrows=1000, encoding="utf-8-sig")
    return preview


if __name__ == "__main__":
    preview = run_cleaning()
    print("\n清洗后数据预览（前5行）:")
    print(preview.head())
