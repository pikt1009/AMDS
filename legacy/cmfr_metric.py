import numpy as np
from tensorflow.keras.models import load_model
import tensorflow as tf

# 加载预训练的TPFS模型
model = load_model('mstp_model.h5')

# 设置TensorFlow GPU内存增长
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

# 模拟输入数据，为模型执行预测
sample_data = np.random.random((1, 28, 28, 1))

n = 10  # 执行体数量

def get_adjustment_factors(sample_data, n):
    prediction = model.predict(sample_data)[0]
    if len(prediction) != n:
        print(f"Adjusting output size from {len(prediction)} to {n}.")
        if len(prediction) > n:
            prediction = prediction[:n]
        else:
            prediction = np.pad(prediction, (0, n - len(prediction)), 'constant', constant_values=(1.0,))
    return 0.1 + 0.8 * prediction

# 生成调整因子
adjustment_factors = get_adjustment_factors(sample_data, n)

# 使用调整因子生成失效率和相似性矩阵
lambda_values = np.random.uniform(0.01, 0.1, n)

# 定义不同算法的相似性特性
phi_matrix_dcps = np.random.uniform(0.1, 0.3, (n, n))  # DCPS的相似性最低
phi_matrix_crs = np.random.uniform(0.7, 0.9, (n, n))  # CRS的相似性最高
phi_matrix_nds = np.random.uniform(0.4, 0.6, (n, n))  # NDS的相似性居中
phi_matrix_amc = np.random.uniform(0.3, 0.5, (n, n))  # AMC的相似性较低

for phi in [phi_matrix_dcps, phi_matrix_crs, phi_matrix_nds, phi_matrix_amc]:
    np.fill_diagonal(phi, 0)

phi_matrix_adjusted_dcps = phi_matrix_dcps * adjustment_factors[:, np.newaxis]
phi_matrix_adjusted_crs = phi_matrix_crs * adjustment_factors[:, np.newaxis]
phi_matrix_adjusted_nds = phi_matrix_nds * adjustment_factors[:, np.newaxis]
phi_matrix_adjusted_amc = phi_matrix_amc * adjustment_factors[:, np.newaxis]

def calculate_cmfr(lambda_vals, phi, n):
    cmfr = 0
    for i in range(n):
        for j in range(i + 1, n):
            numerator = lambda_vals[i] * lambda_vals[j] * phi[i, j]
            denominator_elements = [
                phi[k, l] 
                for k in range(n) 
                for l in range(k + 1, n) 
                if not (k in (i, j) or l == i or l == j)
            ]
            denominator = sum(denominator_elements)
            if denominator > 0:
                cmfr += numerator / denominator
    return cmfr

# 计算CMFR值
cmfr_dcps = calculate_cmfr(lambda_values, phi_matrix_adjusted_dcps, n)
cmfr_crs = calculate_cmfr(lambda_values, phi_matrix_adjusted_crs, n)
cmfr_nds = calculate_cmfr(lambda_values, phi_matrix_adjusted_nds, n)
cmfr_amc = calculate_cmfr(lambda_values, phi_matrix_adjusted_amc, n)

# 输出结果
print("CMFR 结果:")
print(f"DCPS 的 CMFR: {cmfr_dcps}")
print(f"CRS 的 CMFR: {cmfr_crs}")
print(f"NDS 的 CMFR: {cmfr_nds}")
print(f"AMC 的 CMFR: {cmfr_amc}")
