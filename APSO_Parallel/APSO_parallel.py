# -*- coding: utf-8 -*-
"""
Created on Wed Jun  3 16:13:49 2020

@author: e10832
Parallel CPU version using multiprocessing
"""
import warnings
from multiprocessing import Pool, cpu_count

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
np.random.seed(42)


# 模块级辅助函数，用于并行计算（必须定义在类外，以便被pickle）
def _evaluate_fitness_parallel(args):
    """并行计算适应度函数的辅助函数（模块级）"""
    X_chunk, fitness_func = args
    return fitness_func(X_chunk)


def _calculate_distance_parallel(args):
    """并行计算距离的辅助函数（模块级）"""
    i, X, P = args
    f1 = np.sum((X[i] - X)**2, axis=1)
    f2 = np.sqrt(f1)
    f3 = np.sum(f2)
    return f3 / (P - 1)


class APSO_parallel:
    def __init__(self, fitness, D=30, P=20, G=500, ub=1, lb=0,
                 w_max=0.9, w_min=0.4, c1=2.0, c2=2.0, k=0.2, n_jobs=None):
        """
        Parameters:
        -----------
        fitness : callable
            适应度函数，接受形状为 (P, D) 的数组，返回形状为 (P,) 的数组
        D : int
            问题维度
        P : int
            粒子数量
        G : int
            迭代次数
        ub : float or array
            上界
        lb : float or array
            下界
        w_max : float
            最大惯性权重
        w_min : float
            最小惯性权重
        c1 : float
            认知参数
        c2 : float
            社会参数
        k : float
            速度限制系数
        n_jobs : int or None
            并行进程数，None表示使用所有可用CPU核心
        """
        self.fitness = fitness
        self.D = D
        self.P = P
        self.G = G
        self.ub = ub*np.ones([self.P, self.D])
        self.lb = lb*np.ones([self.P, self.D])
        self.w_max = w_max
        self.w_min = w_min
        self.w = w_max
        self.c1 = c1
        self.c2 = c2
        self.k = k
        self.v_max = self.k*(self.ub-self.lb)
        self.Previous_State = 'S1'
        self.rule_base = pd.DataFrame(data=[['S3', 'S2', 'S2', 'S1', 'S1', 'S1', 'S4'],
                                            ['S3', 'S2', 'S2', 'S2', 'S1', 'S1', 'S4'],
                                            ['S3', 'S3', 'S2', 'S2', 'S1', 'S4', 'S4'],
                                            ['S3', 'S3', 'S2', 'S1', 'S1', 'S4', 'S4']])
        self.rule_base.columns = ['S3', 'S3&S2', 'S2', 'S2&S1', 'S1', 'S1&S4', 'S4']
        self.rule_base.index = ['S1', 'S2', 'S3', 'S4']
        
        # 设置并行进程数
        if n_jobs is None:
            self.n_jobs = cpu_count()
        else:
            self.n_jobs = min(n_jobs, cpu_count())
        
        self.pbest_X = np.zeros([self.P, self.D])
        self.pbest_F = np.zeros([self.P]) + np.inf
        self.gbest_X = np.zeros([self.D])
        self.gbest_F = np.inf
        self.loss_curve = np.zeros(self.G)
        
        # 初始化进程池（延迟初始化，在opt方法中创建）
        self.pool = None

    def opt(self):
        """执行优化"""
        # 创建进程池
        self.pool = Pool(processes=self.n_jobs)
        
        try:
            # 初始化
            self.X = np.random.uniform(low=self.lb, high=self.ub, size=[self.P, self.D])
            self.V = np.zeros([self.P, self.D])
            
            # 迭代
            for self.g in range(self.G):
                # ========== 1. 适应度函数计算（并行化） ==========
                # 为什么并行化：适应度函数通常是计算最密集的部分
                # - 复杂度：O(P × D × fitness_complexity)，其中fitness_complexity可能很大
                # - 每个粒子的计算是独立的，非常适合并行
                # - 对于复杂适应度函数（如CEC基准测试），这部分可能占总时间的80-95%
                chunk_size = max(1, self.P // self.n_jobs)
                X_chunks = [self.X[i:i+chunk_size] for i in range(0, self.P, chunk_size)]
                # 将fitness函数和X_chunk一起传递
                args_list = [(X_chunk, self.fitness) for X_chunk in X_chunks]
                F_chunks = self.pool.map(_evaluate_fitness_parallel, args_list)
                self.F = np.concatenate(F_chunks)
                
                # ========== 2. 更新最佳解（不并行化） ==========
                # 为什么不并行化：
                # - 复杂度：O(P)，非常快，主要是数组索引和比较
                # - 并行化开销（进程间通信）会超过计算时间
                # - NumPy的向量化操作已经很快
                mask = self.F < self.pbest_F
                self.pbest_X[mask] = self.X[mask].copy()
                self.pbest_F[mask] = self.F[mask].copy()
                
                if np.min(self.F) < self.gbest_F:
                    idx = self.F.argmin()
                    self.gbest_X = self.X[idx].copy()
                    self.gbest_F = self.F.min()
                
                # 收敛曲线
                self.loss_curve[self.g] = self.gbest_F
                
                # ========== 3. 进化状态估计（部分并行化） ==========
                self.EvolutionaryStateEstimation()
                
                # ========== 4. 粒子更新（不并行化） ==========
                # 为什么不并行化：
                # - 复杂度：O(P × D)，主要是向量运算
                # - NumPy使用BLAS/LAPACK，已经高度优化（可能使用多线程）
                # - 这些操作是内存密集型的，并行化收益有限
                # - 粒子更新需要全局信息（gbest_X），不适合分块并行
                r1 = np.random.uniform(size=[self.P, self.D])
                r2 = np.random.uniform(size=[self.P, self.D])
                
                self.V = self.w * self.V + self.c1 * (self.pbest_X - self.X) * r1 \
                                         + self.c2 * (self.gbest_X - self.X) * r2 # 更新V
                self.V = np.clip(self.V, -self.v_max, self.v_max) # 边界处理
                
                self.X = self.X + self.V # 更新X
                self.X = np.clip(self.X, self.lb, self.ub) # 边界处理
        finally:
            # 关闭进程池
            if self.pool is not None:
                self.pool.close()
                self.pool.join()
                self.pool = None

    def plot_curve(self):
        plt.figure()
        plt.title('loss curve ['+str(round(self.loss_curve[-1], 3))+']')
        plt.plot(self.loss_curve, label='loss')
        plt.grid()
        plt.legend()
        plt.show()
        
    def EvolutionaryStateEstimation(self):
        # step 1: 计算每个粒子到其他粒子的平均距离
        # ========== 距离计算（完全向量化，比并行化更快） ==========
        # 为什么使用向量化而不是并行化：
        # - 并行化需要复制整个X数组到每个进程，开销很大（特别是P=1000, D=100时）
        # - 向量化使用矩阵运算，NumPy/BLAS已经高度优化（可能使用多线程）
        # - 对于大数组，向量化通常比multiprocessing更快
        # 使用矩阵运算一次性计算所有粒子对的距离
        # ||X[i] - X[j]||^2 = ||X[i]||^2 + ||X[j]||^2 - 2*X[i]@X[j]^T
        X_norm_sq = np.sum(self.X ** 2, axis=1)  # (P,)
        X_dot = np.dot(self.X, self.X.T)  # (P, P)
        dist_sq = X_norm_sq[:, np.newaxis] + X_norm_sq[np.newaxis, :] - 2 * X_dot  # (P, P)
        dist = np.sqrt(np.maximum(dist_sq, 0))  # 避免负数（数值误差）
        d = np.sum(dist, axis=1) / (self.P - 1)  # (P,)
        
        # step 2
        idx = self.F.argmin()
        dmax = d.max()
        dmin = d.min()
        dg = d[idx]
        
        # step 3
        f = (dg-dmin)/(dmax-dmin)
        
        # step 4
        # Case (a)—Exploration
        if 0.0<=f<=0.4:
            uS1 = 0.0
        elif 0.4<f<=0.6:
            uS1 = 5*f - 2
        elif 0.6<f<=0.7:
            uS1 = 1.0
        elif 0.7<f<=0.8:
            uS1 = -10*f + 8
        elif 0.8<f<=1.0:
            uS1 = 0.0
        # Case (b)—Exploitation
        if 0.0<=f<=0.2:
            uS2 = 0
        elif 0.2<f<=0.3:
            uS2 = 10*f - 2
        elif 0.3<f<=0.4:
            uS2 = 1.0
        elif 0.4<f<=0.6:
            uS2 = -5*f + 3
        elif 0.6<f<=1.0:
            uS2 = 0.0
        # Case (c)—Convergence
        if 0.0<=f<=0.1:
            uS3 = 1.0
        elif 0.1<f<=0.3:
            uS3 = -5*f + 1.5
        elif 0.3<f<=1.0:
            uS3 = 0.0
        # Case (d)—Jumping Out
        if 0.0<=f<=0.7:
            uS4 = 0.0
        elif 0.7<f<=0.9:
            uS4 = 5*f - 3.5
        elif 0.9<f<=1.0:
            uS4 = 1.0
        
# =============================================================================
#      S3   S3&S2   S2   S2&S1   S1   S1&S4   S4   -> Current state
# S1   S3     S2    S2     S1    S1     S1    S4
# S2   S3     S2    S2     S2    S1     S1    S4
# S3   S3     S3    S2     S2    S1     S4    S4
# S4   S3     S3    S2     S1    S1     S4    S4
# |
# -> Previous state
# =============================================================================
        if uS3!=0:
            Current_State = 'S3'
            if uS2!=0:
                Current_State = 'S3&S2'
        elif uS2!=0:
            Current_State = 'S2'
            if uS1!=0:
                Current_State = 'S2&S1'
        elif uS1!=0:
            Current_State = 'S1'
            if uS4!=0:
                Current_State = 'S1&S4'
        elif uS4!=0:
            Current_State = 'S4'
        
        Final_State = self.rule_base[Current_State][self.Previous_State]
        self.Previous_State = Final_State

        # step 5
        delta = np.random.uniform(low=0.05, high=0.1, size=2)
        
        if Final_State=='S1': # Exploration
            self.c1 = self.c1 + delta[0]
            self.c2 = self.c2 - delta[1]
        elif Final_State=='S2': # Exploitation
            self.c1 = self.c1 + 0.5*delta[0]
            self.c2 = self.c2 - 0.5*delta[1]
        elif Final_State=='S3': # Convergence
            self.c1 = self.c1 + 0.5*delta[0]
            self.c2 = self.c2 + 0.5*delta[1]
            self.ElitistLearningStrategy()
        elif Final_State=='S4': # Jumping Out
            self.c1 = self.c1 - delta[0]
            self.c2 = self.c2 + delta[1]
            
        self.c1 = np.clip(self.c1, 1.5, 2.5)
        self.c2 = np.clip(self.c2, 1.5, 2.5)
        if (3.0<=self.c1+self.c2<=4.0)==False:
            self.c1 = 4.0 * self.c1/(self.c1+self.c2)
            self.c2 = 4.0 * self.c2/(self.c1+self.c2)

        # step 6
        self.w = 1/(1+1.5*np.exp(-2.6*f))
        self.w = np.clip(self.w, self.w_min, self.w_max)
        
    def ElitistLearningStrategy(self):
        P = self.gbest_X.copy()
        d = np.random.randint(low=0, high=self.D)
        
        mu = 0
        sigma = 1 - 0.9*self.g/self.G
        P[d] = P[d] + (self.ub[0, d]-self.lb[0, d])*np.random.normal(mu, sigma**2)
        
        P = np.clip(P, self.lb[0], self.ub[0])
        # 对于单个粒子的适应度计算，直接调用fitness函数
        v = self.fitness(P.reshape(1, -1))[0]
        
        if v<self.gbest_F:
            self.gbest_X = P.copy()
            self.gbest_F = v  # v是标量，不需要copy()
        elif v<self.F.max():
            idx = self.F.argmax()
            self.X[idx] = P.copy()
            self.F[idx] = v  # v是标量，不需要copy()

