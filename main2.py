# -*- coding: utf-8 -*-
"""
基于 GPU-APSO 的 3D 大规模路径规划示例
体现 GPU 并行性：高维度 (D=300) + 大粒子数 (P=1000)
"""
import cupy as cp
import numpy as np
import pandas as pd  # 引入 rule_base 所需

from APSO_Parallel_GPU.APSO_GPU_optimized import APSO_GPU_Optimized

# --- 1. 路径规划参数设定（体现并行规模） ---
START_POINT = cp.array([0.0, 0.0, 0.0])
END_POINT = cp.array([100.0, 100.0, 100.0])
NUM_DIMENSIONS_PER_POINT = 3  # 3D 空间 (x, y, z)
NUM_INTERMEDIATE_POINTS = 100  # N=100 个中间控制点
D_DIMENSION = NUM_INTERMEDIATE_POINTS * NUM_DIMENSIONS_PER_POINT  # D=300
P_PARTICLES = 1000  # P=1000 个粒子并行计算
G_ITERATIONS = 200  # 迭代次数
GRID_SIZE = 100.0  # 搜索空间范围 [0, 100]


# --- 2. GPU 适应度函数（计算瓶颈，并行核心） ---
def fitness_path_planning_gpu_3d(X):
    """
    3D 路径规划适应度函数（完全在 GPU 上运行）
    适应度 = W_dist * 距离 + W_smooth * 平滑度
    """
    P = X.shape[0]  # 粒子数 P=1000
    N = NUM_INTERMEDIATE_POINTS

    # 核心并行操作 1: 数据重塑和广播
    # 将粒子 (P, 3N) 转换成路径点 (P, N+2, 3)
    Path_Points = cp.zeros((P, N + 2, 3), dtype=X.dtype)

    # 放置起点和终点
    Path_Points[:, 0, :] = cp.broadcast_to(START_POINT, (P, 3))
    Path_Points[:, -1, :] = cp.broadcast_to(END_POINT, (P, 3))

    # 放置中间点 (并行重塑 D=300 维数据)
    for i in range(NUM_DIMENSIONS_PER_POINT):
        Path_Points[:, 1:-1, i] = X[:, i::NUM_DIMENSIONS_PER_POINT]

    # --- 代价 1: 路径总长度 (Distance Cost) ---
    # 核心并行操作 2: 计算所有 1000 条路径的距离
    # 这一步计算量大，完全依赖 GPU 上的向量化
    Diff = Path_Points[:, 1:, :] - Path_Points[:, :-1, :]  # (P, N+1, 3)
    Distances = cp.sqrt(cp.sum(Diff ** 2, axis=2))  # (P, N+1)
    Total_Distance = cp.sum(Distances, axis=1)  # (P,)

    C_dist = Total_Distance

    # --- 代价 2: 平滑度代价 (Smoothness Cost) ---
    # 核心并行操作 3: 计算所有 1000 条路径的平滑度
    Acceleration = Path_Points[:, 2:, :] - 2 * Path_Points[:, 1:-1, :] + Path_Points[:, :-2, :]  # (P, N, 3)
    C_smooth = cp.sum(cp.sum(Acceleration ** 2, axis=2), axis=1)  # (P,)

    # --- 总适应度 ---
    W_dist = 1.0
    W_smooth = 1.0  # 提高平滑度权重

    Total_Fitness = W_dist * C_dist + W_smooth * C_smooth

    return Total_Fitness


# --- 3. 运行优化器（APSO_GPU_Optimized 类不变，但使用新参数） ---

# [此处省略了您的 APSO_GPU_Optimized 类定义，因为它已在问题描述中提供]

# 实例化并运行 APSO
optimizer = APSO_GPU_Optimized(
    fitness=fitness_path_planning_gpu_3d,
    D=D_DIMENSION,
    P=P_PARTICLES,
    G=G_ITERATIONS,
    ub=GRID_SIZE,
    lb=0,
)

print(f"--- 启动 APSO-GPU 并行优化 (D={D_DIMENSION}, P={P_PARTICLES}, G={G_ITERATIONS}) ---")
print("计算瓶颈（适应度函数和粒子更新）完全在 GPU 上大规模并行执行...")

# 开始计时（如果环境允许）
# import time
# start_time = time.time()

optimizer.opt()

# end_time = time.time()
# print(f"总运行时间: {end_time - start_time:.2f} 秒")

print(f"\n优化完成。最终全局最佳适应度（最小代价）：{optimizer.gbest_F:.3f}")

# --- 4. 结果可视化（略去 3D 绘图代码，只展示收敛曲线） ---
# 将最佳路径传回 CPU 进行可视化
# gbest_X_cpu = cp.asnumpy(optimizer.gbest_X)
# optimizer.plot_curve() # 绘制收敛曲线

# 提示用户如何查看并行性能
print("\n--- GPU 并行性能体现 ---")
print(
    f"在 {G_ITERATIONS} 次迭代中，您总共计算了 {P_PARTICLES * G_ITERATIONS} 次适应度，每次计算涉及 {D_DIMENSION} 维数据。")
print("由于以下核心计算在 CuPy 中以**矩阵/向量形式**一次性完成，GPU 的并行优势得以体现：")
print("1. **适应度计算 (Fitness)**：对所有 1000 个粒子（路径）的 $C_{\text{dist}}$ 和 $C_{\text{smooth}}$ 同时计算。")
print(
    "2. **粒子更新 (Opt)**：速度和位置更新公式 `self.V = self.w * self.V + ...` 是对形状为 (1000, 300) 的矩阵进行的**元素级并行运算**。")

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import cupy as cp
import numpy as np

# 重新定义主程序中使用的参数
# (确保这些值与您运行优化器时的值相同)
START_POINT_CPU = np.array([0.0, 0.0, 0.0])
END_POINT_CPU = np.array([100.0, 100.0, 100.0])
NUM_INTERMEDIATE_POINTS = 100
GRID_SIZE = 100.0


def visualize_path_3d(gbest_X_cpu, start, end, N_points, final_fitness, grid_size):
    """
    可视化最佳 3D 路径（在 CPU 上使用 Matplotlib 绘制）

    参数:
    - gbest_X_cpu (np.ndarray): 最佳粒子的位置（D 维向量，已从 GPU 传回 CPU）
    - start, end (np.ndarray): 起点和终点坐标 (3,)
    - N_points (int): 中间点的数量 N
    - final_fitness (float): 最终适应度值
    """

    # 1. 重构路径数据
    # D 维向量: [x1, y1, z1, x2, y2, z2, ...]

    # 提取中间点坐标
    x_intermediate = gbest_X_cpu[0::3]
    y_intermediate = gbest_X_cpu[1::3]
    z_intermediate = gbest_X_cpu[2::3]

    # 构建完整的路径坐标
    path_x = np.insert(x_intermediate, 0, start[0])
    path_x = np.append(path_x, end[0])

    path_y = np.insert(y_intermediate, 0, start[1])
    path_y = np.append(path_y, end[1])

    path_z = np.insert(z_intermediate, 0, start[2])
    path_z = np.append(path_z, end[2])

    # 2. 绘制 3D 路径
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # 绘制路径
    ax.plot(path_x, path_y, path_z, 'b-o', linewidth=2, markersize=3, label='Optimized Path')

    # 绘制起点和终点
    ax.plot([path_x[0]], [path_y[0]], [path_z[0]], 'go', markersize=10, label='Start')
    ax.plot([path_x[-1]], [path_y[-1]], [path_z[-1]], 'ro', markersize=10, label='End')

    # 设置图表属性
    ax.set_title(f'APSO Optimized 3D Path (D={len(gbest_X_cpu)}), Cost={final_fitness:.2f}')
    ax.set_xlabel('X Coordinate')
    ax.set_ylabel('Y Coordinate')
    ax.set_zlabel('Z Coordinate')

    # 确保坐标轴比例一致（如果需要显示立方体空间）
    max_range = np.array([path_x.max() - path_x.min(),
                          path_y.max() - path_y.min(),
                          path_z.max() - path_z.min()]).max() / 2.0

    mid_x = (path_x.max() + path_x.min()) / 2.0
    mid_y = (path_y.max() + path_y.min()) / 2.0
    mid_z = (path_z.max() + path_z.min()) / 2.0

    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    ax.legend()
    plt.show()


# --- 调用可视化函数 ---

# 1. 将最佳数据从 GPU 传输回 CPU
gbest_X_cpu = cp.asnumpy(optimizer.gbest_X)

# 2. 绘制收敛曲线
optimizer.plot_curve()

# 3. 绘制 3D 路径
visualize_path_3d(
    gbest_X_cpu,
    START_POINT_CPU,
    END_POINT_CPU,
    NUM_INTERMEDIATE_POINTS,
    optimizer.gbest_F,
    GRID_SIZE
)