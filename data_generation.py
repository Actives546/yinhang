import numpy as np
import pandas as pd

def generate_credit_data(n_samples=500, random_state=42):
    """
    生成银行客户信贷数据
    
    特征：
    - 年龄 (Age): 20-70岁
    - 年收入 (Annual_Income): 5万-50万
    - 负债 (Debt): 0-20万
    - 信用分 (Credit_Score): 350-950分（国内银行实际使用体系）
    
    目标：
    - 信贷额度 (Credit_Limit): 特征的线性加权求和（与线性回归模型对应）
    
    业务逻辑：
    - 年收入：中年达峰后缓慢回落（职业生涯规律）
    - 负债：与年收入正相关
    - 信用分：与年龄正相关（信用记录积累）
    - 信贷额度：特征的线性加权 + 随机噪声
    """
    np.random.seed(random_state)
    
    # 生成特征数据
    age = np.random.randint(20, 71, n_samples)
    
    # ========== 修改2：收入跟年龄的关系改成中年达峰后缓慢回落 ==========
    # 使用二次函数模拟收入随年龄变化：45岁左右达到峰值，然后缓慢下降
    # 公式：base_income = peak_income - a*(age - peak_age)^2
    peak_age = 45  # 收入峰值年龄
    peak_income = 35  # 峰值收入（万元）
    decline_rate = 0.015  # 下降速率
    
    # 计算基础收入：二次函数，中年达峰
    base_income = peak_income - decline_rate * (age - peak_age) ** 2
    
    # 确保收入不会太低（20岁刚工作时收入较低）
    base_income = np.where(age < 25, base_income * 0.6, base_income)  # 25岁以下打6折
    base_income = np.where((age >= 25) & (age < 30), base_income * 0.8, base_income)  # 25-30岁打8折
    
    # 添加随机噪声
    income_noise = np.random.normal(0, 4, n_samples)
    annual_income = np.clip(base_income + income_noise, 5, 50)
    
    # 负债与年收入有一定正相关（收入越高，可能负债越高）
    base_debt = annual_income * 0.3  # 基础负债为年收入的30%
    debt_noise = np.random.normal(0, 2, n_samples)
    debt = np.clip(base_debt + debt_noise, 0, 20)
    
    # ========== 修改3：信用分区间换成国内银行实际用的体系（350-950） ==========
    # 国内银行常用信用分范围：350-950（如百行征信、鹏元征信等）
    # 信用分与年龄有一定正相关（年龄越大，信用记录可能越长）
    base_credit_score = 550 + (age - 20) * 4  # 基础信用分随年龄增长
    credit_score_noise = np.random.normal(0, 60, n_samples)
    credit_score = np.clip(base_credit_score + credit_score_noise, 350, 950).astype(int)
    
    # ========== 修改1：把信贷额度的生成公式改成特征的线性加权求和 ==========
    # 线性模型公式：Credit_Limit = w0 + w1*Age + w2*Annual_Income + w3*Debt + w4*Credit_Score + noise
    
    # 定义权重（业务逻辑）
    w0 = -15.0      # 截距项
    w1 = 0.15       # 年龄权重：年龄越大，额度略微增加（经验和稳定性）
    w2 = 0.85       # 年收入权重：收入越高，额度越高（最重要的因素）
    w3 = -0.60      # 负债权重：负债越高，额度越低（还款能力压力）
    w4 = 0.025      # 信用分权重：信用分越高，额度越高（信用记录好）
    
    # 线性加权求和
    base_limit = w0 + w1 * age + w2 * annual_income + w3 * debt + w4 * credit_score
    
    # 添加随机噪声（模拟现实中的不确定性）
    limit_noise = np.random.normal(0, 1.5, n_samples)
    credit_limit = base_limit + limit_noise
    
    # 确保信贷额度为正值且在合理范围内
    credit_limit = np.clip(credit_limit, 0.5, 50)
    
    # 创建DataFrame
    data = pd.DataFrame({
        'Age': age,
        'Annual_Income': annual_income.round(2),
        'Debt': debt.round(2),
        'Credit_Score': credit_score,
        'Credit_Limit': credit_limit.round(2)
    })
    
    return data

if __name__ == "__main__":
    # 测试数据生成
    data = generate_credit_data()
    print(f"数据形状: {data.shape}")
    print("\n前5行数据:")
    print(data.head())
    print("\n数据统计信息:")
    print(data.describe())
    
    # 验证年龄与收入的关系
    print("\n验证年龄与收入的关系（按年龄分组的平均收入）:")
    data['Age_Group'] = pd.cut(data['Age'], bins=[20, 30, 40, 50, 60, 70], 
                                labels=['20-30', '30-40', '40-50', '50-60', '60-70'])
    print(data.groupby('Age_Group')['Annual_Income'].mean().round(2))
    
    # 验证信用分范围
    print(f"\n信用分范围: {data['Credit_Score'].min()} - {data['Credit_Score'].max()}")
