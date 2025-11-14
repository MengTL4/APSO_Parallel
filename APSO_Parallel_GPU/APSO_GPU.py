# -*- coding: utf-8 -*-
"""
GPU版本的APSO（自适应粒子群优化）算法
使用CuPy进行GPU加速计算
"""
import cupy as cp
import numpy as np
import pandas as pd

cp.random.seed(42)


class APSO_GPU:
    def __init__(self, fitness, D=30, P=20, G=500, ub=1, lb=0,
                 w_max=0.9, w_min=0.4, c1=2.0, c2=2.0, k=0.2):
        """
        GPU版本的APSO初始化

        参数:
        - fitness: 适应度函数（GPU版本，接受CuPy数组）
        - D: 维度
        - P: 粒子数
        - G: 迭代次数
        - ub: 上界
        - lb: 下界
        - w_max, w_min: 惯性权重范围
        - c1, c2: 学习因子
        - k: 速度限制系数
        """
        self.fitness = fitness
        self.D = D
        self.P = P
        self.G = G
        # 使用CuPy创建数组，所有数据都在GPU上
        self.ub = cp.asarray(ub * cp.ones([self.P, self.D]))
        self.lb = cp.asarray(lb * cp.ones([self.P, self.D]))
        self.w_max = w_max
        self.w_min = w_min
        self.w = w_max
        self.c1 = c1
        self.c2 = c2
        self.k = k
        self.v_max = self.k * (self.ub - self.lb)
        self.Previous_State = 'S1'
        # rule_base保持在CPU上（小数据，不需要GPU）
        self.rule_base = pd.DataFrame(data=[['S3', 'S2', 'S2', 'S1', 'S1', 'S1', 'S4'],
                                            ['S3', 'S2', 'S2', 'S2', 'S1', 'S1', 'S4'],
                                            ['S3', 'S3', 'S2', 'S2', 'S1', 'S4', 'S4'],
                                            ['S3', 'S3', 'S2', 'S1', 'S1', 'S4', 'S4']])
        self.rule_base.columns = ['S3', 'S3&S2', 'S2', 'S2&S1', 'S1', 'S1&S4', 'S4']
        self.rule_base.index = ['S1', 'S2', 'S3', 'S4']

        # 所有数组都在GPU上
        self.pbest_X = cp.zeros([self.P, self.D])
        self.pbest_F = cp.zeros([self.P]) + cp.inf
        self.gbest_X = cp.zeros([self.D])
        self.gbest_F = cp.inf
        self.loss_curve = cp.zeros(self.G)

    def opt(self):
        """GPU优化的主循环"""
        # 初始化 - 所有数据在GPU上
        self.X = cp.random.uniform(low=self.lb, high=self.ub, size=[self.P, self.D])
        self.V = cp.zeros([self.P, self.D])

        # 迭代
        for self.g in range(self.G):
            # 适应值计算 - 在GPU上执行
            self.F = self.fitness(self.X)

            # 更新最佳解 - GPU上的向量化操作
            mask = self.F < self.pbest_F
            self.pbest_X[mask] = self.X[mask].copy()
            self.pbest_F[mask] = self.F[mask].copy()

            # 全局最佳解更新
            min_idx = cp.argmin(self.F)
            min_val = cp.min(self.F)
            if min_val < self.gbest_F:
                self.gbest_X = self.X[min_idx].copy()
                self.gbest_F = min_val

            # 收斂曲線
            self.loss_curve[self.g] = self.gbest_F

            # Evolutionary State Estimation
            self.EvolutionaryStateEstimation()

            # 更新速度和位置 - GPU上的向量化操作
            r1 = cp.random.uniform(size=[self.P, self.D])
            r2 = cp.random.uniform(size=[self.P, self.D])

            # 广播gbest_X以匹配X的形状
            gbest_X_broadcast = cp.broadcast_to(self.gbest_X, (self.P, self.D))

            self.V = self.w * self.V + self.c1 * (self.pbest_X - self.X) * r1 \
                     + self.c2 * (gbest_X_broadcast - self.X) * r2
            self.V = cp.clip(self.V, -self.v_max, self.v_max)

            self.X = self.X + self.V
            self.X = cp.clip(self.X, self.lb, self.ub)

    def plot_curve(self):
        """绘制收敛曲线（需要将数据传回CPU）"""
        import matplotlib.pyplot as plt
        loss_cpu = cp.asnumpy(self.loss_curve)
        plt.figure()
        plt.title('loss curve [' + str(round(loss_cpu[-1], 3)) + ']')
        plt.plot(loss_cpu, label='loss')
        plt.grid()
        plt.legend()
        plt.show()

    def EvolutionaryStateEstimation(self):
        """进化状态估计 - 优化GPU计算"""
        # step 1: 计算每个粒子到其他粒子的平均距离
        # 使用向量化操作避免循环
        d = cp.zeros([self.P])
        for i in range(self.P):
            # GPU上的向量化距离计算
            diff = self.X[i] - self.X  # (P, D)
            dist_sq = cp.sum(diff ** 2, axis=1)  # (P,)
            dist = cp.sqrt(dist_sq)
            d[i] = cp.sum(dist) / (self.P - 1)

        # step 2
        idx = cp.argmin(self.F)
        dmax = cp.max(d)
        dmin = cp.min(d)
        dg = d[idx]

        # step 3
        f = (dg - dmin) / (dmax - dmin + 1e-10)  # 添加小值避免除零

        # step 4: 计算隶属度函数
        uS1 = 0.0
        uS2 = 0.0
        uS3 = 0.0
        uS4 = 0.0

        # Case (a)—Exploration
        if 0.0 <= f <= 0.4:
            uS1 = 0.0
        elif 0.4 < f <= 0.6:
            uS1 = 5 * f - 2
        elif 0.6 < f <= 0.7:
            uS1 = 1.0
        elif 0.7 < f <= 0.8:
            uS1 = -10 * f + 8
        elif 0.8 < f <= 1.0:
            uS1 = 0.0

        # Case (b)—Exploitation
        if 0.0 <= f <= 0.2:
            uS2 = 0
        elif 0.2 < f <= 0.3:
            uS2 = 10 * f - 2
        elif 0.3 < f <= 0.4:
            uS2 = 1.0
        elif 0.4 < f <= 0.6:
            uS2 = -5 * f + 3
        elif 0.6 < f <= 1.0:
            uS2 = 0.0

        # Case (c)—Convergence
        if 0.0 <= f <= 0.1:
            uS3 = 1.0
        elif 0.1 < f <= 0.3:
            uS3 = -5 * f + 1.5
        elif 0.3 < f <= 1.0:
            uS3 = 0.0

        # Case (d)—Jumping Out
        if 0.0 <= f <= 0.7:
            uS4 = 0.0
        elif 0.7 < f <= 0.9:
            uS4 = 5 * f - 3.5
        elif 0.9 < f <= 1.0:
            uS4 = 1.0

        # 确定当前状态
        if uS3 != 0:
            Current_State = 'S3'
            if uS2 != 0:
                Current_State = 'S3&S2'
        elif uS2 != 0:
            Current_State = 'S2'
            if uS1 != 0:
                Current_State = 'S2&S1'
        elif uS1 != 0:
            Current_State = 'S1'
            if uS4 != 0:
                Current_State = 'S1&S4'
        elif uS4 != 0:
            Current_State = 'S4'

        Final_State = self.rule_base[Current_State][self.Previous_State]
        self.Previous_State = Final_State

        # step 5: 更新学习因子
        delta = cp.random.uniform(low=0.05, high=0.1, size=2)
        delta_cpu = cp.asnumpy(delta)  # 转换为numpy用于Python计算

        if Final_State == 'S1':  # Exploration
            self.c1 = self.c1 + delta_cpu[0]
            self.c2 = self.c2 - delta_cpu[1]
        elif Final_State == 'S2':  # Exploitation
            self.c1 = self.c1 + 0.5 * delta_cpu[0]
            self.c2 = self.c2 - 0.5 * delta_cpu[1]
        elif Final_State == 'S3':  # Convergence
            self.c1 = self.c1 + 0.5 * delta_cpu[0]
            self.c2 = self.c2 + 0.5 * delta_cpu[1]
            self.ElitistLearningStrategy()
        elif Final_State == 'S4':  # Jumping Out
            self.c1 = self.c1 - delta_cpu[0]
            self.c2 = self.c2 + delta_cpu[1]

        self.c1 = np.clip(self.c1, 1.5, 2.5)
        self.c2 = np.clip(self.c2, 1.5, 2.5)
        if not (3.0 <= self.c1 + self.c2 <= 4.0):
            self.c1 = 4.0 * self.c1 / (self.c1 + self.c2)
            self.c2 = 4.0 * self.c2 / (self.c1 + self.c2)

        # step 6: 更新惯性权重
        self.w = 1 / (1 + 1.5 * np.exp(-2.6 * float(f)))
        self.w = np.clip(self.w, self.w_min, self.w_max)

    def ElitistLearningStrategy(self):
        """精英学习策略 - GPU版本"""
        P = self.gbest_X.copy()
        d = cp.random.randint(low=0, high=self.D)

        mu = 0
        sigma = 1 - 0.9 * self.g / self.G
        P[d] = P[d] + (self.ub[0, d] - self.lb[0, d]) * cp.random.normal(mu, sigma ** 2)

        P = cp.clip(P, self.lb[0], self.ub[0])
        v = self.fitness(P.reshape(1, -1))[0]

        if v < self.gbest_F:
            self.gbest_X = P.copy()
            self.gbest_F = v
        elif v < cp.max(self.F):
            idx = cp.argmax(self.F)
            self.X[idx] = P.copy()
            self.F[idx] = v
