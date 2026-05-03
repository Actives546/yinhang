import numpy as np
import pandas as pd

def generate_credit_data(n_samples=500, random_state=42):
    """
    生成银行客户信贷数据
    
    特征：
    - 年龄 (Age): 20-70岁
    - 年收入 (Annual_Income): 5万-50万
    - 负债 (Debt): 0-20万
    - 信用分 (Credit_Score): 300-850分
    
    目标：
    - 信贷额度 (Credit_Limit): 根据特征计算的目标值
    
    业务逻辑：
    - 年龄在30-50岁之间信用额度较高（工作稳定）
    - 年收入越高，信贷额度越高
    - 负债越低，信贷额度越高
    - 信用分越高，信贷额度越高
    """
    np.random.seed(random_state)
    
    # 生成特征数据
    age = np.random.randint(20, 71, n_samples)
    
    # 年收入与年龄有一定正相关（25-50岁收入增长较快）
    base_income = 5 + (age - 20) * 0.5  # 基础收入随年龄增长
    income_noise = np.random.normal(0, 5, n_samples)
    annual_income = np.clip(base_income + income_noise, 5, 50)
    
    # 负债与年收入有一定正相关（收入越高，可能负债越高）
    base_debt = annual_income * 0.3  # 基础负债为年收入的30%
    debt_noise = np.random.normal(0, 2, n_samples)
    debt = np.clip(base_debt + debt_noise, 0, 20)
    
    # 信用分与年龄有一定正相关（年龄越大，信用记录可能越长）
    base_credit_score = 500 + (age - 20) * 5  # 基础信用分随年龄增长
    credit_score_noise = np.random.normal(0, 50, n_samples)
    credit_score = np.clip(base_credit_score + credit_score_noise, 300, 850).astype(int)
    
    # 计算信贷额度（目标变量）
    # 业务逻辑：
    # 1. 年龄因子：25-50岁最优
    age_factor = np.where((age >= 25) & (age <= 50), 1.0, 
                         np.where(age < 25, 0.7, 0.8))
    
    # 2. 年收入因子：收入越高，因子越高
    income_factor = annual_income / 10
    
    # 3. 负债因子：负债越低，因子越高
    debt_factor = np.maximum(0.5, 1 - debt / annual_income)
    
    # 4. 信用分因子：信用分越高，因子越高
    credit_score_factor = credit_score / 600
    
    # 基础额度 = 年收入的5%
    base_limit = annual_income * 0.5
    
    # 综合计算信贷额度
    credit_limit = base_limit * age_factor * income_factor * debt_factor * credit_score_factor
    
    # 添加一些随机噪声
    credit_limit = credit_limit + np.random.normal(0, 1, n_samples)
    
    # 确保信贷额度为正值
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
