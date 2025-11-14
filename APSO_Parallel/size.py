# --- 2. CPU 适应度函数 (使用 NumPy) ---
# 必须使用 NumPy 数组，以便在 CPU 进程中传递和计算
import numpy as np

from APSO_Parallel.APSO_parallel import APSO_parallel

START_POINT = np.array([0.0, 0.0, 0.0])
END_POINT = np.array([100.0, 100.0, 100.0])
NUM_DIMENSIONS_PER_POINT = 3
NUM_INTERMEDIATE_POINTS = 100
D_DIMENSION = NUM_INTERMEDIATE_POINTS * NUM_DIMENSIONS_PER_POINT
P_PARTICLES = 1000
G_ITERATIONS = 200
GRID_SIZE = 100.0


def fitness_path_planning_cpu_3d(X):
    """
    3D 路径规划适应度函数（完全在 NumPy 上运行）

    参数:
    - X (np.ndarray): 粒子位置，形状 (P, D)。D=3N。

    返回:
    - F (np.ndarray): 适应度值，形状 (P,)。
    """
    P = X.shape[0]
    N = NUM_INTERMEDIATE_POINTS

    # 1. 准备路径点的 NumPy 数组 (P, N+2, 3)
    Path_Points = np.zeros((P, N + 2, 3), dtype=X.dtype)

    # 放置起点和终点 (NumPy 广播)
    Path_Points[:, 0, :] = START_POINT
    Path_Points[:, -1, :] = END_POINT

    # 放置中间点
    for i in range(NUM_DIMENSIONS_PER_POINT):
        Path_Points[:, 1:-1, i] = X[:, i::NUM_DIMENSIONS_PER_POINT]

    # --- 代价 1: 路径总长度 (Distance Cost) ---
    # 核心并行操作：计算所有 P 条路径的距离
    Diff = Path_Points[:, 1:, :] - Path_Points[:, :-1, :]  # (P, N+1, 3)
    Distances = np.sqrt(np.sum(Diff ** 2, axis=2))  # (P, N+1)
    Total_Distance = np.sum(Distances, axis=1)  # (P,)
    C_dist = Total_Distance

    # --- 代价 2: 平滑度代价 (Smoothness Cost) ---
    # 计算二阶差分 (加速度)
    Acceleration = Path_Points[:, 2:, :] - 2 * Path_Points[:, 1:-1, :] + Path_Points[:, :-2, :]  # (P, N, 3)
    C_smooth = np.sum(np.sum(Acceleration ** 2, axis=2), axis=1)  # (P,)

    # --- 总适应度 ---
    W_dist = 1.0
    W_smooth = 1.0

    Total_Fitness = W_dist * C_dist + W_smooth * C_smooth

    return Total_Fitness


# --- 3. 运行优化器 ---

# 初始化并运行 APSO_parallel
# 注意: n_jobs=None 会自动使用所有 CPU 核心进行并行计算
optimizer_cpu = APSO_parallel(
    fitness=fitness_path_planning_cpu_3d,
    D=D_DIMENSION,
    P=P_PARTICLES,
    G=G_ITERATIONS,
    ub=GRID_SIZE,
    lb=0,
    n_jobs=None  # 使用所有 CPU 核心
)

print(f"--- 启动 APSO-CPU 并行优化 (D={D_DIMENSION}, P={P_PARTICLES}, G={G_ITERATIONS}) ---")
print(f"将使用 {optimizer_cpu.n_jobs} 个 CPU 核心并行计算适应度...")

optimizer_cpu.opt()

print(f"\n优化完成。最终全局最佳适应度（最小代价）：{optimizer_cpu.gbest_F:.3f}")

# --- 4. 3D 路径可视化代码 ---

import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


# 注意：这里我们使用 NumPy 数据，无需 cp.asnumpy() 转换

def visualize_path_3d(gbest_X_cpu, start, end, N_points, final_fitness):
    """可视化最佳 3D 路径 (CPU 版本)"""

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
    ax.set_title(f'APSO Optimized 3D Path (CPU Parallel)\nCost={final_fitness:.2f}')
    ax.set_xlabel('X Coordinate')
    ax.set_ylabel('Y Coordinate')
    ax.set_zlabel('Z Coordinate')

    ax.legend()
    plt.show()


# --- 执行可视化 ---

# 1. 绘制收敛曲线
optimizer_cpu.plot_curve()

# 2. 绘制 3D 路径
visualize_path_3d(
    optimizer_cpu.gbest_X,  # gbest_X 本身就是 NumPy 数组
    START_POINT,
    END_POINT,
    NUM_INTERMEDIATE_POINTS,
    optimizer_cpu.gbest_F
)