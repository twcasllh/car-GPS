# -*- coding: utf-8 -*-
"""
出租车GPS数据处理与可视化系统 - 主程序入口

实训项目：出租车GPS数据的时空分析与可视化
数据规模：约1.8GB，4700万条记录
"""
import os
import time

from config import ensure_dirs, OUTPUT_DIR


def print_banner():
    print(r"""
╔══════════════════════════════════════════════════════╗
║        出租车GPS数据处理与可视化系统                  ║
║        Taxi GPS Data Processing System               ║
╚══════════════════════════════════════════════════════╝
    """)


def show_menu():
    """显示功能菜单"""
    print("""
请选择要执行的功能:
┌─────────────────────────────────────────────────────┐
│  [1] 数据清洗     - 时间转换、去重、异常数据删除       │
│  [2] 数据分析     - OD提取、聚类、统计分布分析         │
│  [3] 可视化       - 轨迹图、热力图、统计图表           │
│  [4] 预测建模     - 乘客需求预测、ETA预测              │
│  [5] 完整流程     - 依次执行清洗→分析→可视化→预测       │
│  [6] 仅执行1-2    - 清洗 + 分析（适合大数据快速验证）   │
│  [0] 退出                                              │
└─────────────────────────────────────────────────────┘
    """)


def run_full_pipeline(skip_prediction=False):
    """
    执行完整数据处理流程

    Args:
        skip_prediction: 是否跳过预测（数据量太大时可跳过）
    """
    ensure_dirs()
    start_time = time.time()

    # ---- 模块1: 数据清洗 ----
    print("\n" + "█" * 60)
    print("█  第一步: 数据清洗")
    print("█" * 60)
    from data_cleaning import run_cleaning
    try:
        preview = run_cleaning()
        print("\n[OK] 数据清洗完成")
    except Exception as e:
        print(f"\n[ERROR] 数据清洗失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # ---- 模块2: 数据分析 ----
    print("\n" + "█" * 60)
    print("█  第二步: 数据分析")
    print("█" * 60)
    from data_analysis import run_all_analysis
    try:
        analysis_results = run_all_analysis()
        print("\n[OK] 数据分析完成")
    except Exception as e:
        print(f"\n[ERROR] 数据分析失败: {e}")
        import traceback
        traceback.print_exc()
        return

    # ---- 模块3: 可视化 ----
    print("\n" + "█" * 60)
    print("█  第三步: 可视化")
    print("█" * 60)
    from visualization import run_all_visualization
    try:
        run_all_visualization()
        print("\n[OK] 可视化完成")
    except Exception as e:
        print(f"\n[ERROR] 可视化失败: {e}")
        import traceback
        traceback.print_exc()

    # ---- 模块4: 预测 ----
    if not skip_prediction:
        print("\n" + "█" * 60)
        print("█  第四步: 预测建模")
        print("█" * 60)
        from prediction import run_all_prediction
        try:
            run_all_prediction()
            print("\n[OK] 预测建模完成")
        except Exception as e:
            print(f"\n[ERROR] 预测建模失败: {e}")
            import traceback
            traceback.print_exc()

    elapsed = time.time() - start_time
    print("\n" + "█" * 60)
    print(f"█  全部流程完成! 总耗时: {elapsed/60:.1f} 分钟")
    print(f"█  输出目录: {OUTPUT_DIR}")
    print("█" * 60)


def main():
    """主函数"""
    print_banner()

    # 检查数据文件
    data_path = os.path.join("file", "TaxiData.csv")
    if not os.path.exists(data_path):
        print(f"[警告] 数据文件不存在: {data_path}")
        print("请确保 TaxiData.csv 在 file/ 目录下")
    else:
        size_gb = os.path.getsize(data_path) / (1024**3)
        print(f"[INFO] 数据文件: {data_path} ({size_gb:.2f} GB)")

    while True:
        show_menu()
        try:
            choice = input("请输入选项 [0-6]: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n退出系统")
            break

        if choice == "1":
            from data_cleaning import run_cleaning
            run_cleaning()

        elif choice == "2":
            from data_analysis import run_all_analysis
            run_all_analysis()

        elif choice == "3":
            from visualization import run_all_visualization
            run_all_visualization()

        elif choice == "4":
            from prediction import run_all_prediction
            run_all_prediction()

        elif choice == "5":
            run_full_pipeline(skip_prediction=False)

        elif choice == "6":
            run_full_pipeline(skip_prediction=True)

        elif choice == "0":
            print("退出系统. 感谢使用!")
            break

        else:
            print("无效选项，请输入 0-6")

        print()  # 空行


if __name__ == "__main__":
    main()
