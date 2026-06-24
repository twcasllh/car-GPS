# 深圳出租车GPS数据分析与可视化系统

## 项目概述

基于深圳出租车GPS轨迹数据（约1.8GB，4700万条记录），完成数据清洗、数据分析、可视化展示和预测建模四大模块的完整实训项目。

---

## 一、技术栈

| 层级 | 技术 |
|------|------|
| 后端数据处理 | Python 3.10, Pandas, NumPy, Scikit-learn, XGBoost |
| 前端展示 | HTML5, CSS3, JavaScript (Canvas), 百度地图 API v3.0 |
| 可视化 | Matplotlib, Folium, 百度地图覆盖物 |
| 数据格式 | CSV (输入), JSON (前端数据), PNG/HTML (图表) |

---

## 二、项目结构

```
项目实训/
├── config.py                 # 全局配置（路径、阈值、DBSCAN参数）
├── utils.py                  # 工具函数（Haversine距离、时间解析）
├── data_cleaning.py          # 模块1：数据清洗（两阶段流水线）
├── data_analysis.py          # 模块2：7项数据分析
├── visualization.py          # 模块3：5种可视化图表
├── prediction.py             # 模块4：RandomForest + XGBoost 预测
├── main.py                   # 主入口（交互式菜单）
├── generate_frontend_data.py # 前端JSON数据导出
├── frontend/
│   ├── index.html            # 单页应用（4个标签页）
│   └── data/                 # 前端JSON数据
│       ├── trajectory_samples.json   # 12辆样本车轨迹
│       ├── hotspots.json             # 24小时分段热点数据
│       ├── od_flows.json             # 1500条OD流向
│       ├── time_distribution.json    # 乘客时间分布
│       ├── road_speeds.json          # 道路平均速度
│       └── summary_stats.json        # 汇总统计
├── output/
│   ├── cleaned/cleaned_taxi_data.csv # 清洗后数据 (2.0 GB, 39M行)
│   ├── analysis/                     # 7个分析结果CSV
│   └── figures/                      # 5张图表PNG/HTML
└── file/TaxiData.csv                 # 原始数据 (1.8 GB, 47M行)
```

---

## 三、数据清洗

| 指标 | 数值 |
|------|------|
| 原始行数 | 46,927,855 |
| 坐标越界删除 | 134,246 |
| 超速删除 | 18 |
| 重复删除 | 1 |
| 异常车辆删除 | 3,614 辆 |
| **清洗后行数** | **39,043,098** |
| 删除率 | 16.80% |

清洗策略：
- **Pass 1**: 逐块读取（50万行/块）→ 缺失过滤 → 坐标范围过滤 → 速度过滤 → 跨chunk去重 → 累积车辆统计 → 写入中间CSV
- **Pass 2**: 读取中间CSV → 过滤异常车辆 → 日期推断（时间回退检测） → 写入最终CSV

异常车辆判定：
- 速度始终为0（zero_speed_ratio ≥ 99%）: 106辆
- 平均速度 > 120km/h: 0辆
- 载客状态全程不变: 3,604辆

---

## 四、数据分析结果

| 指标 | 数值 |
|------|------|
| OD对 | 515,734 |
| DBSCAN热点簇 | 50个（噪声率 1.3%） |
| 平均行程距离 | 4.70 km |
| 平均行程时长 | 819 秒 (13.7 分钟) |
| 道路平均速度 | 20.24 km/h |
| 平均载客车辆/分钟 | 4,756 辆 |
| 短途 (<4km) | 324,588 (63%) |
| 中途 (4-8km) | 108,024 (21%) |
| 长途 (>8km) | 83,122 (16%) |

---

## 五、预测模型表现

| 模型 | 算法 | R² | MAE |
|------|------|-----|------|
| 乘客需求预测 | RandomForest | 0.6115 | 1.63 |
| ETA预测 | XGBoost | 0.6528 | 3.7 分钟 |

特征重要性（ETA）：OD距离 (77.2%) > 欧氏距离 (13.0%) > 小时 (4.8%) > 起终点坐标 (~5%)

---

## 六、前端系统

### 页面结构

| 标签 | 功能 | 技术 |
|------|------|------|
| 🗺️ 轨迹查询 | 12辆车、速度彩色轨迹回放、上下客标注、播放控制 | BMap.Polyline + Marker |
| 🔥 热力分析 | 24时段独立热点密度、DBSCAN聚类 | BMap.Circle 网格密度 |
| 🌊 OD流向 | 1500条流向线、颜色/粗细编码、滑块调节数量+过滤 | BMap.Polyline |
| 📊 数据概览 | Canvas柱状图/饼图/折线图、统计卡片 | Canvas 2D API |

### 性能优化

- **懒加载地图**: 首次切换面板时才创建对应的百度地图实例
- **visibility:hidden**: 替代 display:none，地图容器尺寸始终保留
- **按需加载数据**: 各面板独立加载所需JSON
- **同色段合并**: 轨迹渲染时合并相邻同速段，减少折线数量
- **对数归一化**: OD流向颜色使用 √(log) 尺度，红橙黄蓝色层次分明

### 百度地图 API

- AK: `z2hXoaHIhbcGnL7qxCJ1WI4Q3OMc3LBJ`
- 接口: JavaScript API v3.0（浏览器端）
- 用到: BMap.Map, BMap.Point, BMap.Polyline, BMap.Marker, BMap.Label, BMap.Circle, BMap.NavigationControl

---

## 七、运行方式

```bash
# 1. 安装依赖
pip install pandas numpy scikit-learn matplotlib folium xgboost

# 2. 运行后端处理
python main.py          # 交互式菜单，选 [5] 完整流程

# 3. 生成前端数据
python generate_frontend_data.py

# 4. 启动前端
cd frontend && python -m http.server 8080
# 浏览器打开 http://localhost:8080
```

---

## 八、关键问题与解决

| 问题 | 解决方案 |
|------|----------|
| 46M行内存溢出 | 分块处理 (chunksize=500K)，两阶段流水线 |
| numpy timedelta64 无 total_seconds | 改用 `/ np.timedelta64(1, 's')` |
| parquet 依赖缺失 | 改用CSV中间格式 |
| 前端卡顿 | 懒加载地图 + visibility切换 + 按需加载数据 |
| 热力图各时段相同 | 按小时分组重新计算网格密度 |
| OD流向全蓝色 | √(log) 归一化替代线性归一化，颜色层次分明 |
| 统计图表错位 | 改用 CSS Grid 2列布局 + overflow:hidden |
| GBK编码错误 | 替换 R² → R2 避免特殊字符 |

---

## 九、百度地图 AK 申请流程

1. 访问 [百度地图开放平台](https://lbsyun.baidu.com/)
2. 注册/登录 → 控制台 → 创建应用
3. 应用类型：**浏览器端**
4. 启用服务：**JavaScript API v3.0**
5. 获取 AK，替换 `index.html` 中的 `ak=xxx` 参数
