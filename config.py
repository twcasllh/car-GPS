# -*- coding: utf-8 -*-
"""
出租车GPS数据处理系统 - 全局配置参数
"""
import os

# ==================== 路径配置 ====================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "file")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
CLEANED_DIR = os.path.join(OUTPUT_DIR, "cleaned")
ANALYSIS_DIR = os.path.join(OUTPUT_DIR, "analysis")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

# 输入文件
RAW_DATA_PATH = os.path.join(DATA_DIR, "TaxiData.csv")

# 输出文件
CLEANED_DATA_PATH = os.path.join(CLEANED_DIR, "cleaned_taxi_data.csv")
OD_DATA_PATH = os.path.join(ANALYSIS_DIR, "od_data.csv")
HOTSPOT_PATH = os.path.join(ANALYSIS_DIR, "hotspot_clusters.csv")
PASSENGER_TIME_DIST_PATH = os.path.join(ANALYSIS_DIR, "passenger_time_dist.csv")
OD_DISTANCE_TIME_PATH = os.path.join(ANALYSIS_DIR, "od_distance_time.csv")
ROAD_SPEED_PATH = os.path.join(ANALYSIS_DIR, "road_speed.csv")
OCCUPIED_VEHICLE_PATH = os.path.join(ANALYSIS_DIR, "occupied_vehicle_count.csv")
TRIP_DISTANCE_CLASS_PATH = os.path.join(ANALYSIS_DIR, "trip_distance_class.csv")

# ==================== CPU配置 ====================
# 使用CPU核心数的一半（留一些给系统）
N_JOBS = max(1, os.cpu_count() // 2 - 1) if os.cpu_count() else 1

# ==================== CSV读取配置 ====================
CSV_COLUMNS = ["vehicle_id", "time_str", "longitude", "latitude", "occupancy", "speed"]
CSV_DTYPES = {
    "vehicle_id": "int32",
    "time_str": "str",
    "longitude": "float64",
    "latitude": "float64",
    "occupancy": "int8",
    "speed": "float64",
}
CHUNKSIZE = 500000  # 每批读取50万行

# ==================== 时间配置 ====================
BASE_DATE = "2016-01-01"  # 基准日期（数据中无日期，使用虚拟日期）

# ==================== 地理围栏（深圳范围） ====================
LON_MIN, LON_MAX = 113.7, 114.6
LAT_MIN, LAT_MAX = 22.4, 22.8

# ==================== 数据清洗阈值 ====================
MAX_SPEED_KMH = 120.0       # 道路最高限速 km/h
MIN_TRIP_DISTANCE_KM = 0.1  # 最短有效行程距离 km

# ==================== 距离分类阈值 ====================
SHORT_TRIP_THRESHOLD = 4.0   # 短途 < 4km
MEDIUM_TRIP_THRESHOLD = 8.0  # 中途 4~8km，长途 > 8km

# ==================== DBSCAN聚类参数 ====================
DBSCAN_EPS = 0.003           # 邻域半径（经纬度，约300m）
DBSCAN_MIN_SAMPLES = 15      # 核心点最小邻域点数
CLUSTER_SAMPLE_SIZE = 200000 # 采样点数（数据量过大时采样）

# ==================== 时间窗口配置 ====================
TIME_WINDOW_1MIN = "1min"
TIME_WINDOW_15MIN = "15min"
TIME_WINDOW_1H = "1H"

# ==================== 预测模块配置 ====================
FORECAST_HORIZON = 15        # 预测时间范围（分钟）


def ensure_dirs():
    """确保所有输出目录存在"""
    for d in [OUTPUT_DIR, CLEANED_DIR, ANALYSIS_DIR, FIGURES_DIR]:
        os.makedirs(d, exist_ok=True)
