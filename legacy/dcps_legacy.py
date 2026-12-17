import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model

# 加载预训练的MSTP模型
mstp_model = load_model('model_MSTP.h5')

# 初始化权重
weights = np.array([0.5, 0.3, 0.2])  # 初始权重 [ωd, ωh, ωc]
alpha_0, beta_0, gamma_0, delta_0 = 0.4, 0.3, 0.2, 0.1  # 奖励函数初始权重
alpha_max, beta_max, gamma_max, delta_max = 0.5, 0.4, 0.3, 0.2  # 奖励函数权重最大值
# 初始化权重
weights = np.array([0.5, 0.3, 0.2])  # 初始权重 [wd, wh, wc]
alpha = 0.4  # 学习率
beta = 0.3   # 权重调整因子
gamma = 0.2  # 折扣因子
delta = 0.1  # 动作选择噪声

# Q表的初始化
Q = np.zeros((3, 3))  # 3个状态，3个动作

# 设置执行体数量为10个
executors = [f'executor{i}' for i in range(1, 11)]

def assess_threat_level(network_traffic_data, threshold=0.5):
    """
    使用MSTP模型评估当前网络流量的威胁等级,并检测未知威胁。
    :param network_traffic_data: 网络流量特征数据
    :param threshold: 置信度阈值
    :return: 当前网络流量的威胁等级向量，包括已知和未知威胁类别
    """
    # 获取模型预测
    threat_level = mstp_model.predict(network_traffic_data)
    
    # 计算最大置信度
    max_confidence = np.max(threat_level, axis=1)
    
    # 初始化未知威胁概率列
    unknown_threat_probabilities = np.zeros((threat_level.shape[0], 1))
    
    # 将置信度低于阈值的样本标记为未知威胁类别
    unknown_indices = max_confidence < threshold
    unknown_threat_probabilities[unknown_indices, 0] = 1.0  # 设置未知威胁的概率为 1
    
    # 在威胁等级矩阵中添加未知威胁概率列
    extended_threat_level = np.hstack([threat_level, unknown_threat_probabilities])
    
    return extended_threat_level, unknown_indices

def load_cvss_scores(cvss_csv_path, executors):
    """
    从CVSS CSV文件加载与执行体相关的漏洞评分。
    """
    cvss_data = pd.read_csv(cvss_csv_path)
    cvss_scores = {}
    num_vulnerabilities_per_executor = 4  # 假设每个执行体有4个漏洞
    for executor in executors:
        executor_scores = cvss_data.sample(n=num_vulnerabilities_per_executor)['cvss_score'].tolist()
        cvss_scores[executor] = executor_scores
    return cvss_scores

def generate_adjustment_plan(executors, defense_capabilities, history_confidences, homogeneity, unknown_indices, fixed_plan, redundancy_level):
    """
    生成调整计划，考虑冗余度 R。
    :param redundancy_level: 冗余级别 R
    """
    if np.any(unknown_indices):
        adjustment_plan = fixed_plan[:redundancy_level]  # 仅选择前 R 个执行器
    else:
        # 增加随机性，确保方案多样性
        combined_scores = (weights[0] * np.array(defense_capabilities) +
                           weights[1] * np.array(history_confidences) +
                           weights[2] * (1 - homogeneity))
        # 加入随机扰动
        combined_scores += np.random.normal(0, 0.1, size=combined_scores.shape)  # 加入高斯噪声
        sorted_indices = np.argsort(combined_scores)[::-1]
        adjustment_plan = [executors[i] for i in sorted_indices[:redundancy_level]]  # 仅选择前 R 个执行器
    return adjustment_plan

def generate_vulnerability_matrix(executors, cvss_scores):
    """
    生成每个执行实体的漏洞矩阵。
    """
    vulnerability_matrices = []
    for executor in executors:
        cvss_scores_for_executor = cvss_scores.get(executor)
        if cvss_scores_for_executor is not None:
            vulnerability_vectors = []
            for score in cvss_scores_for_executor:
                weights = np.random.dirichlet(np.ones(10)) * (score / 10)
                vulnerability_vectors.append(weights)
            vulnerability_matrices.append(np.array(vulnerability_vectors))
        else:
            raise ValueError(f"Could not find CVSS scores for executor '{executor}'.")
    return vulnerability_matrices

def calculate_defense_capability(threat_level, vulnerability_matrix):
    """
    计算执行实体的防御能力。
    """
    defense_capabilities = []
    for vm in vulnerability_matrix:
        weighted_risks = np.dot(threat_level, vm.T)
        total_risk = np.sum(weighted_risks, axis=1).mean()
        defense_capabilities.append(total_risk)
    return np.array(defense_capabilities)

def calculate_history_confidence(Ri, Ci_prev, η=0.8, φ=0.7, λ=0.1, Δt=1):
    """
    计算历史置信度。
    """
    return η * Ci_prev + (1 - η) * (φ * Ri + (1 - φ) * np.exp(-λ * Δt))

def calculate_homogeneity(executors, history_data):
    """
    计算异构度。
    """
    num_executors = len(executors)
    H = np.zeros((num_executors, num_executors))
    for i in range(num_executors):
        for j in range(num_executors):
            similarity = np.dot(history_data[i], history_data[j]) / (np.linalg.norm(history_data[i]) * np.linalg.norm(history_data[j]))
            H[i, j] = 1 - similarity
    return np.mean(H)

def update_weights(state, action):
    """
    根据当前状态和动作的Q值动态调整权重。
    :param state: 当前状态
    :param action: 选择的动作
    """
    global weights, Q
    
    # 获取当前状态-动作对的Q值
    q_value = Q[state, action]
    
    # 根据Q值调整权重
    if action == 0:  # 增加 wd
        weights[0] = min(weights[0] + alpha * q_value, 1.0)
    elif action == 1:  # 增加 wh
        weights[1] = min(weights[1] + alpha * q_value, 1.0)
    elif action == 2:  # 增加 wc
        weights[2] = min(weights[2] + alpha * q_value, 1.0)
    
    # 确保权重和为 1
    total = np.sum(weights)
    weights /= total

def choose_action(state, t, T):
    """
    基于当前状态选择动作，使用ε-greedy策略。
    """
    epsilon = max(0.01, 0.1 * (1 - t / T))  # 动态衰减探索率
    if np.random.rand() < epsilon:
        return np.random.choice(3)
    else:
        return np.argmax(Q[state])

def calculate_reward(defense_prev, defense_current, homogeneity_prev, homogeneity_current, confidence_prev, confidence_current, threat_reward, t, T):
    """
    计算奖励值。
    """
    delta_D = np.mean(defense_current) - np.mean(defense_prev)
    delta_H = -(np.var(homogeneity_current) - np.var(homogeneity_prev))
    delta_C = np.abs(np.mean(confidence_current) - np.mean(confidence_prev))
    delta_T = threat_reward

    alpha_t = alpha_0 * (1 - t / T)
    beta_t = beta_0 + (t / T) * (beta_max - beta_0)
    gamma_t = gamma_0 + (t / T) * (gamma_max - gamma_0)
    delta_t = delta_0 + (t / T) * (delta_max - delta_0)

    reward = alpha_t * delta_D + beta_t * delta_H + gamma_t * delta_C + delta_t * delta_T
    return reward

def calculate_adjustment_period(executor_sets):
    """
    计算调度动态周期性。
    :param executor_sets: 每次调整后的在线执行器集合列表
    :return: 调度动态周期性（当前调度方案直到下次出现相同调度方案时的总调度方案数量）
    """
    adjustment_periods = []
    last_adjustment_index = 0
    for i in range(1, len(executor_sets)):
        if executor_sets[i] == executor_sets[last_adjustment_index]:
            adjustment_periods.append(i - last_adjustment_index)
            last_adjustment_index = i
    # 如果没有任何调整，返回总迭代次数
    return np.mean(adjustment_periods) if adjustment_periods else len(executor_sets)

def update_q_table(state, action, reward, next_state):
    """
    使用Q-learning算法更新Q表。
    """
    global Q
    best_next_action = np.argmax(Q[next_state])
    td_target = reward + gamma * Q[next_state, best_next_action]
    td_error = td_target - Q[state, action]
    Q[state, action] += alpha * td_error
    
def calculate_psi(p_h, p_ip, n, T_d, T_a):
    """
    计算入侵成功概率（PSI）。
    :param p_h: 执行体异常概率
    :param p_ip: 攻击者入侵输入代理的概率
    :param n: 执行体数量
    :param T_d: 动态调整周期
    :param T_a: 攻击者入侵单个组件的时间
    :return: PSI值
    """
    exponent = np.floor(T_d / T_a)
    term1 = (1 - p_h) ** (n - 1)
    term2 = 1 - (1 - p_ip) ** (n ** exponent)
    psi = term1 * term2
    return psi

def calculate_cmfr(lambdas, similarity_matrix):
    """
    计算公共模式故障率（CMFR）。
    :param lambdas: 执行体故障率列表
    :param similarity_matrix: 执行体之间的相似性矩阵
    :return: CMFR值
    """
    n = len(lambdas)
    numerator = 0
    denominator = 0
    for i in range(n):
        for j in range(i + 1, n):
            numerator += lambdas[i] * lambdas[j] * similarity_matrix[i, j]
    for k in range(n):
        for l in range(k + 1, n):
            denominator += similarity_matrix[k, l]
    cmfr = numerator / denominator if denominator != 0 else 0
    return cmfr

def test_dynamics(model_path, executors, cvss_csv_path, fixed_plan, redundancy_level, num_iterations=1000):
    global weights, Q
    model = load_model(model_path)
    print("Model loaded successfully.")

    # 加载CVSS评分
    cvss_scores = load_cvss_scores(cvss_csv_path, executors)
    
    # 生成漏洞矩阵
    vulnerability_matrix = generate_vulnerability_matrix(executors, cvss_scores)

    # 记录调整后的在线执行器集合
    adjusted_executor_sets = []

    # 创建一个DataFrame来存储每次迭代的结果
    results = []

    # 初始化前一次状态的值
    defense_prev = np.zeros(len(executors))      # 初始防御能力
    homogeneity_prev = 0.0                       # 初始异构度
    confidence_prev = np.zeros(len(executors))    # 初始历史置信度
    threat_reward = 0.0                          # 初始威胁奖励

    # 定义安全评估参数
    p_h = 0.1  # 执行体异常概率
    p_ip = 0.2  # 攻击者入侵输入代理的概率
    T_a = 10  # 攻击者入侵单个组件的时间
    lambdas = np.random.rand(len(executors))  # 随机生成执行体故障率
    similarity_matrix = np.random.rand(len(executors), len(executors))  # 随机生成相似性矩阵

    for iteration in range(num_iterations):
        # 示例数据
        network_traffic_data = np.random.rand(1, *model.input_shape[1:])  # 用实际的网络流量数据替换

        # 评估威胁等级
        threat_level_with_unknown, unknown_indices = assess_threat_level(network_traffic_data, threshold=0.5)

        # 计算防御能力
        defense_capabilities = calculate_defense_capability(threat_level_with_unknown, vulnerability_matrix)

        # 假设有历史成功率和历史表现数据
        Ri = np.random.rand(len(executors))  # 随机生成的任务成功率
        Ci_prev = np.random.rand(len(executors))  # 随机生成与 executors 长度一致的历史置信度
        history_confidences = [calculate_history_confidence(Ri[i], Ci_prev[i]) for i in range(len(executors))]

        # 计算异构度
        history_data = np.random.rand(len(executors), 10)  # 假设的历史表现数据
        homogeneity = calculate_homogeneity(executors, history_data)

        # 选择动作并更新权重
        current_state = 0  # 假设当前状态为 0
        action = choose_action(current_state, iteration, num_iterations)
        update_weights(current_state, action)

        # 生成调整计划
        adjustment_plan = generate_adjustment_plan(executors, defense_capabilities, history_confidences, homogeneity, unknown_indices, fixed_plan, redundancy_level)
        adjusted_executor_set = tuple(adjustment_plan[:redundancy_level])
        adjusted_executor_sets.append(adjusted_executor_set)

        # 计算威胁奖励（示例：假设未知威胁概率越高，奖励越低）
        threat_reward = 1.0 - np.mean(threat_level_with_unknown[:, -1])  # 最后一列为未知威胁概率

        # 计算奖励
        reward = calculate_reward(
            defense_prev, defense_capabilities,
            homogeneity_prev, homogeneity,
            confidence_prev, history_confidences,
            threat_reward, iteration, num_iterations
        )

        # 更新Q表
        next_state = (current_state + 1) % 3
        update_q_table(current_state, action, reward, next_state)

        # 计算PSI和CMFR
        T_d = calculate_adjustment_period(adjusted_executor_sets)
        psi = calculate_psi(p_h, p_ip, len(executors), T_d, T_a)
        cmfr = calculate_cmfr(lambdas, similarity_matrix)

        # 保存当前状态为前一次状态
        defense_prev = defense_capabilities.copy()
        homogeneity_prev = homogeneity
        confidence_prev = history_confidences.copy()

        # 将结果保存到DataFrame中
        results.append({
            "Iteration": iteration + 1,
            "Threat Level": threat_level_with_unknown.tolist(),
            "Adjustment Plan": adjustment_plan,
            "Updated Weights": weights.tolist(),
            "Reward": reward,
            "Adjusted Executor Set": list(adjusted_executor_set),
            "PSI": psi,
            "CMFR": cmfr
        })

    # 将结果保存到CSV文件
    results_df = pd.DataFrame(results)
    results_df.to_csv(f"dcps_results_R_{redundancy_level}.csv", index=False)
    print(f"Adjustment Period (T_d): {T_d}")

if __name__ == "__main__":
    model_path = "model_MSTP.h5"
    cvss_csv_path = "vulnerability_db.csv"
    executors = [f'executor{i}' for i in range(1, 11)]
    fixed_plan = executors[:3]

    for redundancy_level in [5]:
        print(f"Testing with redundancy level R = {redundancy_level}")
        test_dynamics(model_path, executors, cvss_csv_path, fixed_plan, redundancy_level)