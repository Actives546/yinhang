import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, Optional
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

def prepare_data(data: pd.DataFrame, 
                 target_column: str = 'Credit_Limit',
                 test_size: float = 0.2,
                 random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """
    准备训练和测试数据
    
    参数:
        data: 包含特征和目标变量的DataFrame
        target_column: 目标变量列名
        test_size: 测试集比例
        random_state: 随机种子
        
    返回:
        X_train, X_test, y_train, y_test, 特征缩放器
    """
    # 分离特征和目标变量
    X = data.drop(target_column, axis=1).values
    y = data[target_column].values
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    
    # 特征标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    return X_train_scaled, X_test_scaled, y_train, y_test, scaler

def train_linear_regression(X_train: np.ndarray, 
                            y_train: np.ndarray) -> LinearRegression:
    """
    训练线性回归模型
    
    参数:
        X_train: 训练集特征
        y_train: 训练集目标变量
        
    返回:
        训练好的线性回归模型
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model

def evaluate_model(model: LinearRegression,
                  X_test: np.ndarray,
                  y_test: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    评估模型性能
    
    参数:
        model: 训练好的模型
        X_test: 测试集特征
        y_test: 测试集目标变量
        
    返回:
        预测值, 评估指标字典
    """
    # 预测
    y_pred = model.predict(X_test)
    
    # 计算评估指标
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)
    
    metrics = {
        'MSE': mse,
        'RMSE': rmse,
        'R2': r2
    }
    
    return y_pred, metrics

def plot_prediction_vs_actual(y_test: np.ndarray,
                               y_pred: np.ndarray,
                               save_path: Optional[str] = None,
                               show_plot: bool = True) -> None:
    """
    绘制预测额度 vs 真实额度的散点图
    
    参数:
        y_test: 真实值
        y_pred: 预测值
        save_path: 图片保存路径（可选）
        show_plot: 是否显示图表
    """
    plt.figure(figsize=(10, 8))
    
    # 绘制散点图
    plt.scatter(y_test, y_pred, alpha=0.6, color='blue', edgecolor='k')
    
    # 绘制理想的预测线（y=x）
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='理想预测线')
    
    # 计算并绘制回归线
    z = np.polyfit(y_test, y_pred, 1)
    p = np.poly1d(z)
    plt.plot(y_test, p(y_test), 'g-', linewidth=1.5, 
             label=f'回归线: y={z[0]:.2f}x+{z[1]:.2f}')
    
    plt.xlabel('真实信贷额度 (万元)', fontsize=12)
    plt.ylabel('预测信贷额度 (万元)', fontsize=12)
    plt.title('预测额度 vs 真实额度散点图', fontsize=16, pad=20)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"预测vs真实散点图已保存到: {save_path}")
    
    # 显示图表
    if show_plot:
        plt.show()
    else:
        plt.close()

def plot_residuals_histogram(y_test: np.ndarray,
                             y_pred: np.ndarray,
                             save_path: Optional[str] = None,
                             show_plot: bool = True) -> None:
    """
    绘制残差的直方图
    
    参数:
        y_test: 真实值
        y_pred: 预测值
        save_path: 图片保存路径（可选）
        show_plot: 是否显示图表
    """
    # 计算残差
    residuals = y_test - y_pred
    
    plt.figure(figsize=(10, 8))
    
    # 绘制直方图
    ax = sns.histplot(residuals, kde=True, bins=30, color='steelblue', edgecolor='k')
    
    # 绘制残差均值线
    mean_residual = np.mean(residuals)
    plt.axvline(x=mean_residual, color='red', linestyle='--', linewidth=2, 
                label=f'残差均值: {mean_residual:.4f}')
    
    # 绘制零线
    plt.axvline(x=0, color='green', linestyle='-', linewidth=1.5, label='零残差线')
    
    plt.xlabel('残差 (万元)', fontsize=12)
    plt.ylabel('频数', fontsize=12)
    plt.title('残差分布直方图', fontsize=16, pad=20)
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    
    # 添加统计信息文本
    stats_text = f"残差统计:\n"
    stats_text += f"均值: {mean_residual:.4f}\n"
    stats_text += f"标准差: {np.std(residuals):.4f}\n"
    stats_text += f"最小值: {np.min(residuals):.4f}\n"
    stats_text += f"最大值: {np.max(residuals):.4f}"
    
    plt.text(0.95, 0.95, stats_text, transform=ax.transAxes, 
             fontsize=10, verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # 保存图片
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"残差直方图已保存到: {save_path}")
    
    # 显示图表
    if show_plot:
        plt.show()
    else:
        plt.close()

def print_model_coefficients(model: LinearRegression, 
                             feature_names: list) -> None:
    """
    打印模型系数
    
    参数:
        model: 训练好的线性回归模型
        feature_names: 特征名称列表
    """
    print("\n模型系数分析:")
    print("-" * 60)
    print(f"{'特征名称':<20} {'系数值':<15} {'影响方向':<10}")
    print("-" * 60)
    
    for name, coef in zip(feature_names, model.coef_):
        direction = "正向" if coef > 0 else "负向"
        print(f"{name:<20} {coef:<15.4f} {direction:<10}")
    
    print("-" * 60)
    print(f"截距项: {model.intercept_:.4f}")

def run_training_pipeline(data: pd.DataFrame,
                          target_column: str = 'Credit_Limit',
                          test_size: float = 0.2,
                          random_state: int = 42,
                          save_plots: bool = True,
                          show_plots: bool = True) -> Tuple[LinearRegression, Dict[str, float]]:
    """
    完整的模型训练和评估流程
    
    参数:
        data: 包含特征和目标变量的DataFrame
        target_column: 目标变量列名
        test_size: 测试集比例
        random_state: 随机种子
        save_plots: 是否保存图表
        show_plots: 是否显示图表
        
    返回:
        训练好的模型, 评估指标字典
    """
    print("=" * 60)
    print("模型训练与评估")
    print("=" * 60)
    
    # 1. 准备数据
    print("\n1. 准备数据...")
    feature_names = [col for col in data.columns if col != target_column]
    print(f"   特征: {feature_names}")
    print(f"   目标变量: {target_column}")
    
    X_train, X_test, y_train, y_test, scaler = prepare_data(
        data, target_column, test_size, random_state
    )
    
    print(f"   训练集样本数: {X_train.shape[0]}")
    print(f"   测试集样本数: {X_test.shape[0]}")
    
    # 2. 训练模型
    print("\n2. 训练线性回归模型...")
    model = train_linear_regression(X_train, y_train)
    print("   模型训练完成!")
    
    # 3. 打印模型系数
    print_model_coefficients(model, feature_names)
    
    # 4. 评估模型
    print("\n3. 评估模型性能...")
    y_pred, metrics = evaluate_model(model, X_test, y_test)
    
    print("\n模型评估指标:")
    print("-" * 40)
    print(f"均方误差 (MSE): {metrics['MSE']:.4f}")
    print(f"均方根误差 (RMSE): {metrics['RMSE']:.4f}")
    print(f"决定系数 (R2): {metrics['R2']:.4f}")
    print("-" * 40)
    
    # 解释R²
    r2_value = metrics['R2']
    if r2_value >= 0.9:
        r2_interpretation = "模型拟合效果非常好"
    elif r2_value >= 0.7:
        r2_interpretation = "模型拟合效果较好"
    elif r2_value >= 0.5:
        r2_interpretation = "模型拟合效果一般"
    else:
        r2_interpretation = "模型拟合效果较差"
    print(f"R2 解释: {r2_interpretation} (可解释 {r2_value*100:.1f}% 的变异)")
    
    # 5. 绘制图表
    print("\n4. 绘制模型评估图表...")
    
    # 预测vs真实散点图
    pred_vs_actual_path = 'prediction_vs_actual.png' if save_plots else None
    plot_prediction_vs_actual(y_test, y_pred, save_path=pred_vs_actual_path, show_plot=show_plots)
    
    # 残差直方图
    residuals_path = 'residuals_histogram.png' if save_plots else None
    plot_residuals_histogram(y_test, y_pred, save_path=residuals_path, show_plot=show_plots)
    
    print("\n" + "=" * 60)
    print("模型训练与评估完成!")
    print("=" * 60)
    
    return model, metrics

if __name__ == "__main__":
    # 测试模型训练模块
    from data_generation import generate_credit_data
    
    # 生成数据
    data = generate_credit_data()
    
    # 运行训练流程
    model, metrics = run_training_pipeline(data, save_plots=False, show_plots=False)
