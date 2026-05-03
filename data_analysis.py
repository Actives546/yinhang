import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional

def calculate_correlation(data: pd.DataFrame) -> pd.DataFrame:
    """
    计算特征间的相关系数矩阵
    
    参数:
        data: 包含特征和目标变量的DataFrame
        
    返回:
        相关系数矩阵
    """
    correlation_matrix = data.corr()
    return correlation_matrix

def plot_correlation_heatmap(correlation_matrix: pd.DataFrame, 
                              save_path: Optional[str] = None,
                              show_plot: bool = True) -> None:
    """
    绘制相关系数热力图
    
    参数:
        correlation_matrix: 相关系数矩阵
        save_path: 图片保存路径（可选）
        show_plot: 是否显示图表
    """
    plt.figure(figsize=(10, 8))
    
    # 创建热力图
    ax = sns.heatmap(
        correlation_matrix,
        annot=True,
        cmap='coolwarm',
        vmin=-1,
        vmax=1,
        center=0,
        square=True,
        linewidths=0.5,
        fmt='.2f',
        annot_kws={'size': 12}
    )
    
    plt.title('特征相关系数热力图', fontsize=16, pad=20)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"热力图已保存到: {save_path}")
    
    # 显示图表
    if show_plot:
        plt.show()
    else:
        plt.close()

def plot_feature_distributions(data: pd.DataFrame,
                                save_path: Optional[str] = None,
                                show_plot: bool = True) -> None:
    """
    绘制各特征的分布直方图
    
    参数:
        data: 包含特征和目标变量的DataFrame
        save_path: 图片保存路径（可选）
        show_plot: 是否显示图表
    """
    n_features = len(data.columns)
    n_rows = 2
    n_cols = 3
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 10))
    axes = axes.flatten()
    
    for i, column in enumerate(data.columns):
        ax = axes[i]
        sns.histplot(data[column], kde=True, ax=ax, bins=30)
        ax.set_title(f'{column} 分布', fontsize=12)
        ax.set_xlabel(column)
        ax.set_ylabel('频数')
    
    # 隐藏多余的子图
    for j in range(i + 1, n_rows * n_cols):
        fig.delaxes(axes[j])
    
    plt.suptitle('各特征分布直方图', fontsize=16, y=1.02)
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"特征分布图已保存到: {save_path}")
    
    # 显示图表
    if show_plot:
        plt.show()
    else:
        plt.close()

def analyze_data(data: pd.DataFrame,
                 save_plots: bool = True,
                 show_plots: bool = True) -> pd.DataFrame:
    """
    完整的数据分析流程
    
    参数:
        data: 包含特征和目标变量的DataFrame
        save_plots: 是否保存图表
        show_plots: 是否显示图表
        
    返回:
        相关系数矩阵
    """
    print("=" * 60)
    print("数据分析报告")
    print("=" * 60)
    
    # 基本统计信息
    print("\n1. 数据基本信息:")
    print(f"   样本数量: {data.shape[0]}")
    print(f"   特征数量: {data.shape[1] - 1}")
    print(f"   目标变量: Credit_Limit")
    
    # 统计描述
    print("\n2. 数据统计描述:")
    print(data.describe().round(2))
    
    # 计算相关系数
    print("\n3. 相关系数矩阵:")
    correlation_matrix = calculate_correlation(data)
    print(correlation_matrix.round(2))
    
    # 分析相关系数
    print("\n4. 与目标变量(Credit_Limit)的相关关系:")
    target_correlation = correlation_matrix['Credit_Limit'].sort_values(ascending=False)
    for feature, corr in target_correlation.items():
        if feature != 'Credit_Limit':
            corr_str = "强正相关" if corr > 0.5 else ("中等正相关" if corr > 0.3 else 
                     "弱正相关" if corr > 0 else ("弱负相关" if corr > -0.3 else 
                     "中等负相关" if corr > -0.5 else "强负相关"))
            print(f"   {feature}: {corr:.4f} ({corr_str})")
    
    # 绘制热力图
    print("\n5. 绘制相关系数热力图...")
    heatmap_path = 'correlation_heatmap.png' if save_plots else None
    plot_correlation_heatmap(correlation_matrix, save_path=heatmap_path, show_plot=show_plots)
    
    # 绘制特征分布图
    print("6. 绘制特征分布图...")
    dist_path = 'feature_distributions.png' if save_plots else None
    plot_feature_distributions(data, save_path=dist_path, show_plot=show_plots)
    
    print("\n" + "=" * 60)
    print("数据分析完成!")
    print("=" * 60)
    
    return correlation_matrix

if __name__ == "__main__":
    # 测试数据分析模块
    from data_generation import generate_credit_data
    
    # 生成数据
    data = generate_credit_data()
    
    # 进行数据分析
    analyze_data(data, save_plots=False, show_plots=False)
