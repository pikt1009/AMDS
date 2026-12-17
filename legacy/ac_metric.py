import numpy as np
from tensorflow.keras.models import load_model
import tensorflow as tf

# 加载训练好的 MSTP 模型
model = load_model('mstp_model.h5')

# 为了避免GPU内存过度占用，设置TensorFlow内存增长
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError as e:
        print(e)

# 模拟输入数据
sample_data = np.random.random((1, 28, 28, 1))

# 使用模型进行预测，获取流量检测结果 H，每个算法使用相同的 H
predictions = model.predict(sample_data)
H = predictions[0]

# 定义四个调度算法的函数
def dcps_scheduling(n, R):
    j = 7
    omega = 4
    Ei_V = np.random.rand(n, j + 1, omega)
    d_values = []
    for i in range(n):
        Ei_V_i = Ei_V[i]
        di = np.dot(H, Ei_V_i)
        d_values.append((i, di.sum()))
    d_values_sorted = sorted(d_values, key=lambda x: x[1])
    return [x[0] for x in d_values_sorted[:R]]

def crs_scheduling(n, R):
    executors = np.arange(n)
    np.random.shuffle(executors)
    return executors[:R]

def nds_scheduling(n, R):
    scores = np.random.normal(loc=0.5, scale=0.1, size=n)
    sorted_executors = np.argsort(scores)
    return sorted_executors[:R]

def amc_scheduling(n, R, feedback):
    scores = np.random.rand(n)
    scores += feedback
    sorted_executors = np.argsort(scores)
    return sorted_executors[:R]

# 定义评估动态性的函数
def evaluate_dynamism(scheduling_function, periods, n, R, extra_param=None):
    previous_schedule = None
    adjustment_periods = []

    for period in range(periods):
        if extra_param is not None:
            current_schedule = scheduling_function(n, R, extra_param)
        else:
            current_schedule = scheduling_function(n, R)

        if previous_schedule is not None and not np.array_equal(previous_schedule, current_schedule):
            adjustment_periods.append(period)

        previous_schedule = current_schedule

        # 每100个周期输出动态性
        if (period + 1) % 100 == 0:
            if len(adjustment_periods) > 1:
                T_d = sum(np.diff(adjustment_periods)) / len(adjustment_periods)
            else:
                T_d = float('inf')
            print(f"Period: {period + 1}, Average Adjustment Period (T_d): {T_d}")

# 设定参数
n_executors = 10
R = 3
periods = 1000  # 模拟周期总数
feedback = np.random.rand(n_executors) * 0.1  # 模拟反馈

# 评估各算法的动态性，尝试增加DCPS动态性通过增加干扰项或其他调整
print("Evaluating DCPS:")
evaluate_dynamism(dcps_scheduling, periods, n_executors, R)

print("\nEvaluating CRS:")
evaluate_dynamism(crs_scheduling, periods, n_executors, R)

print("\nEvaluating NDS:")
evaluate_dynamism(nds_scheduling, periods, n_executors, R)

print("\nEvaluating AMC:")
evaluate_dynamism(amc_scheduling, periods, n_executors, R, feedback)
