"""
银行信贷额度预测分析系统
================================

功能模块:
1. 数据生成模块 (data_generation.py) - 生成模拟的银行客户信贷数据
2. 数据分析模块 (data_analysis.py) - 特征相关分析和可视化
3. 模型训练模块 (model_training.py) - 线性回归模型训练和评估

作者: 数据科学团队
日期: 2026-05-02
"""

import matplotlib.pyplot as plt

# 配置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# 导入各功能模块
from data_generation import generate_credit_data
from data_analysis import analyze_data
from model_training import run_training_pipeline

def main():
    """
    主函数 - 执行完整的信贷额度预测分析流程
    """
    print("=" * 70)
    print("银行信贷额度预测分析系统")
    print("=" * 70)
    print("\n本系统将执行以下步骤:")
    print("1. 生成500条模拟的银行客户信贷数据")
    print("2. 分析特征间的相关关系并绘制热力图")
    print("3. 建立线性回归模型预测信贷额度")
    print("4. 绘制预测结果图和残差图")
    print("5. 输出模型评估指标 (RMSE, R2)")
    print("\n" + "=" * 70)
    
    # ====================
    # 步骤1: 生成数据
    # ====================
    print("\n【步骤1】生成模拟数据...")
    print("-" * 70)
    
    # 生成500条数据
    data = generate_credit_data(n_samples=500, random_state=42)
    
    print(f"成功生成 {data.shape[0]} 条数据, 包含 {data.shape[1]} 个特征")
    print("\n数据示例 (前5行):")
    print(data.head())
    print("\n数据统计摘要:")
    print(data.describe().round(2))
    
    # ====================
    # 步骤2: 数据分析
    # ====================
    print("\n【步骤2】特征相关性分析...")
    print("-" * 70)
    
    # 执行数据分析，包括相关系数计算和热力图绘制
    correlation_matrix = analyze_data(
        data, 
        save_plots=True,    # 保存图表到文件
        show_plots=False    # 不显示图表（仅保存到文件）
    )
    
    # ====================
    # 步骤3: 模型训练
    # ====================
    print("\n【步骤3】训练线性回归模型...")
    print("-" * 70)
    
    # 执行模型训练和评估
    model, metrics = run_training_pipeline(
        data,
        target_column='Credit_Limit',
        test_size=0.2,       # 20% 数据用于测试
        random_state=42,
        save_plots=True,     # 保存图表到文件
        show_plots=False     # 不显示图表（仅保存到文件）
    )
    
    # ====================
    # 步骤4: 汇总结果
    # ====================
    print("\n" + "=" * 70)
    print("分析结果汇总")
    print("=" * 70)
    
    print("\n生成的图表文件:")
    print("  - correlation_heatmap.png: 特征相关系数热力图")
    print("  - feature_distributions.png: 各特征分布直方图")
    print("  - prediction_vs_actual.png: 预测额度 vs 真实额度散点图")
    print("  - residuals_histogram.png: 残差分布直方图")
    
    print("\n模型评估指标:")
    print(f"  - 均方根误差 (RMSE): {metrics['RMSE']:.4f} 万元")
    print(f"  - 决定系数 (R2): {metrics['R2']:.4f}")
    
    # 解释R2
    r2_value = metrics['R2']
    if r2_value >= 0.9:
        r2_level = "优秀"
    elif r2_value >= 0.7:
        r2_level = "良好"
    elif r2_value >= 0.5:
        r2_level = "一般"
    else:
        r2_level = "需要改进"
    
    print(f"  - R2 评价: {r2_level} (模型可解释 {r2_value*100:.1f}% 的目标变量变异)")
    
    print("\n业务洞察:")
    print("  1. 相关分析可以帮助银行了解哪些因素对信贷额度影响最大")
    print("  2. 线性回归模型可以作为自动化信贷审批的辅助工具")
    print("  3. 残差分析可以帮助识别异常客户和改进模型")
    
    print("\n" + "=" * 70)
    print("分析完成!")
    print("=" * 70)
    
    return model, metrics

if __name__ == "__main__":
    # 执行主函数
    model, metrics = main()
