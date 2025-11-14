# -*- coding: utf-8 -*-
"""
GPU版本的APSO主程序
使用CuPy进行GPU加速计算
"""

import time
import functools
import sys
import os

from APSO_Parallel_GPU.APSO_GPU_optimized import APSO_GPU_Optimized

# 添加父目录到路径，以便导入CEC模块
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
# 添加当前目录到路径，以便导入本地模块
sys.path.append(os.path.dirname(__file__))

import numpy as np
import pandas as pd
import cupy as cp

from APSO_GPU import APSO_GPU
from benchmark_gpu import *
from CEC import dimension, bound_X, ideal_F

# 检查GPU是否可用
try:
    cp.cuda.Device(0).use()
    gpu_name = cp.cuda.runtime.getDeviceProperties(0)['name']
    if isinstance(gpu_name, bytes):
        gpu_name = gpu_name.decode('utf-8')
    print(f"使用GPU: {gpu_name}")
    USE_GPU = True
except:
    print("警告: 无法使用GPU，将回退到CPU")
    print("注意: CPU模式性能较慢，建议安装CuPy以使用GPU加速")
    USE_GPU = False
    # 如果没有GPU，需要修改导入，但为了简化，这里假设有GPU
    # 实际使用时应该安装CuPy

D = 100
G = 500
P = 1000
run_times = 1
table = pd.DataFrame(np.zeros([6, 36]), index=['avg', 'std', 'worst', 'best', 'ideal', 'time'])
loss_curves = np.zeros([G, 36])
F_table = np.zeros([run_times, 36])

print("开始GPU加速的APSO优化...")
print(f"参数设置: D={D}, P={P}, G={G}, run_times={run_times}")
print(f"总共需要运行 {run_times} 次 × {36} 个基准函数 = {run_times * 36} 次优化")
print("-" * 60)

# 记录总开始时间
total_start_time = time.time()

for t in range(run_times):
    item = 0

    # Sphere
    ub = bound_X.Sphere()[1] * cp.ones(dimension.Sphere(D))
    lb = bound_X.Sphere()[0] * cp.ones(dimension.Sphere(D))
    optimizer = APSO_GPU_Optimized(fitness=Sphere,
                         D=dimension.Sphere(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Sphere()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Rastrigin
    ub = bound_X.Rastrigin()[1] * cp.ones(dimension.Rastrigin(D))
    lb = bound_X.Rastrigin()[0] * cp.ones(dimension.Rastrigin(D))
    optimizer = APSO_GPU_Optimized(fitness=Rastrigin,
                         D=dimension.Rastrigin(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Rastrigin()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Ackley
    ub = bound_X.Ackley()[1] * cp.ones(dimension.Ackley(D))
    lb = bound_X.Ackley()[0] * cp.ones(dimension.Ackley(D))
    optimizer = APSO_GPU_Optimized(fitness=Ackley,
                         D=dimension.Ackley(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Ackley()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Griewank
    ub = bound_X.Griewank()[1] * cp.ones(dimension.Griewank(D))
    lb = bound_X.Griewank()[0] * cp.ones(dimension.Griewank(D))
    optimizer = APSO_GPU_Optimized(fitness=Griewank,
                         D=dimension.Griewank(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Griewank()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Schwefel_P222
    ub = bound_X.Schwefel_P222()[1] * cp.pi * cp.ones(dimension.Schwefel_P222(D))
    lb = bound_X.Schwefel_P222()[0] * cp.pi * cp.ones(dimension.Schwefel_P222(D))
    optimizer = APSO_GPU_Optimized(fitness=Schwefel_P222,
                         D=dimension.Schwefel_P222(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Schwefel_P222()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Rosenbrock
    ub = bound_X.Rosenbrock()[1] * cp.ones(dimension.Rosenbrock(D))
    lb = bound_X.Rosenbrock()[0] * cp.ones(dimension.Rosenbrock(D))
    optimizer = APSO_GPU_Optimized(fitness=Rosenbrock,
                         D=dimension.Rosenbrock(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Rosenbrock()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Sehwwefel_P221
    ub = bound_X.Sehwwefel_P221()[1] * cp.ones(dimension.Sehwwefel_P221(D))
    lb = bound_X.Sehwwefel_P221()[0] * cp.ones(dimension.Sehwwefel_P221(D))
    optimizer = APSO_GPU_Optimized(fitness=Sehwwefel_P221,
                         D=dimension.Sehwwefel_P221(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Sehwwefel_P221()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Quartic
    ub = bound_X.Quartic()[1] * cp.ones(dimension.Quartic(D))
    lb = bound_X.Quartic()[0] * cp.ones(dimension.Quartic(D))
    optimizer = APSO_GPU_Optimized(fitness=Quartic,
                         D=dimension.Quartic(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Quartic()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Schwefel_P12
    ub = bound_X.Schwefel_P12()[1] * cp.ones(dimension.Schwefel_P12(D))
    lb = bound_X.Schwefel_P12()[0] * cp.ones(dimension.Schwefel_P12(D))
    optimizer = APSO_GPU_Optimized(fitness=Schwefel_P12,
                         D=dimension.Schwefel_P12(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Schwefel_P12()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Penalized1
    ub = bound_X.Penalized1()[1] * cp.ones(dimension.Penalized1(D))
    lb = bound_X.Penalized1()[0] * cp.ones(dimension.Penalized1(D))
    optimizer = APSO_GPU_Optimized(fitness=Penalized1,
                         D=dimension.Penalized1(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Penalized1()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Penalized2
    ub = bound_X.Penalized2()[1] * cp.ones(dimension.Penalized2(D))
    lb = bound_X.Penalized2()[0] * cp.ones(dimension.Penalized2(D))
    optimizer = APSO_GPU_Optimized(fitness=Penalized2,
                         D=dimension.Penalized2(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Penalized2()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Schwefel_226
    ub = bound_X.Schwefel_226()[1] * cp.ones(dimension.Schwefel_226(D))
    lb = bound_X.Schwefel_226()[0] * cp.ones(dimension.Schwefel_226(D))
    optimizer = APSO_GPU_Optimized(fitness=Schwefel_226,
                         D=dimension.Schwefel_226(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Schwefel_226(D)
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Step
    ub = bound_X.Step()[1] * cp.ones(dimension.Step(D))
    lb = bound_X.Step()[0] * cp.ones(dimension.Step(D))
    optimizer = APSO_GPU_Optimized(fitness=Step,
                         D=dimension.Step(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Step()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Kowalik
    ub = bound_X.Kowalik()[1] * cp.ones(dimension.Kowalik())
    lb = bound_X.Kowalik()[0] * cp.ones(dimension.Kowalik())
    optimizer = APSO_GPU_Optimized(fitness=Kowalik,
                         D=dimension.Kowalik(), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Kowalik()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # ShekelFoxholes
    ub = bound_X.ShekelFoxholes()[1] * cp.ones(dimension.ShekelFoxholes())
    lb = bound_X.ShekelFoxholes()[0] * cp.ones(dimension.ShekelFoxholes())
    optimizer = APSO_GPU_Optimized(fitness=ShekelFoxholes,
                         D=dimension.ShekelFoxholes(), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.ShekelFoxholes()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # GoldsteinPrice
    ub = bound_X.GoldsteinPrice()[1] * cp.ones(dimension.GoldsteinPrice())
    lb = bound_X.GoldsteinPrice()[0] * cp.ones(dimension.GoldsteinPrice())
    optimizer = APSO_GPU_Optimized(fitness=GoldsteinPrice,
                         D=dimension.GoldsteinPrice(), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.GoldsteinPrice()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Shekel5
    Shekel5 = functools.partial(Shekel, m=5)
    ub = bound_X.Shekel()[1] * cp.ones(dimension.Shekel())
    lb = bound_X.Shekel()[0] * cp.ones(dimension.Shekel())
    optimizer = APSO_GPU_Optimized(fitness=Shekel5,
                         D=dimension.Shekel(), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Shekel()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Branin
    branin_bounds = cp.asarray(bound_X.Branin())
    ub = branin_bounds[2:] * cp.ones(dimension.Branin())
    lb = branin_bounds[:2] * cp.ones(dimension.Branin())
    optimizer = APSO_GPU_Optimized(fitness=Branin,
                         D=dimension.Branin(), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Branin()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Hartmann3
    ub = bound_X.Hartmann3()[1] * cp.ones(dimension.Hartmann3())
    lb = bound_X.Hartmann3()[0] * cp.ones(dimension.Hartmann3())
    optimizer = APSO_GPU_Optimized(fitness=Hartmann3,
                         D=dimension.Hartmann3(), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Hartmann3()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Shekel7
    Shekel7 = functools.partial(Shekel, m=7)
    ub = bound_X.Shekel()[1] * cp.ones(dimension.Shekel())
    lb = bound_X.Shekel()[0] * cp.ones(dimension.Shekel())
    optimizer = APSO_GPU_Optimized(fitness=Shekel7,
                         D=dimension.Shekel(), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Shekel()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Shekel10
    Shekel10 = functools.partial(Shekel, m=10)
    ub = bound_X.Shekel()[1] * cp.ones(dimension.Shekel())
    lb = bound_X.Shekel()[0] * cp.ones(dimension.Shekel())
    optimizer = APSO_GPU_Optimized(fitness=Shekel10,
                         D=dimension.Shekel(), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Shekel()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # SixHumpCamelBack
    ub = bound_X.SixHumpCamelBack()[1] * cp.ones(dimension.SixHumpCamelBack())
    lb = bound_X.SixHumpCamelBack()[0] * cp.ones(dimension.SixHumpCamelBack())
    optimizer = APSO_GPU_Optimized(fitness=SixHumpCamelBack,
                         D=dimension.SixHumpCamelBack(), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.SixHumpCamelBack()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Hartmann6
    ub = bound_X.Hartmann6()[1] * cp.ones(dimension.Hartmann6())
    lb = bound_X.Hartmann6()[0] * cp.ones(dimension.Hartmann6())
    optimizer = APSO_GPU_Optimized(fitness=Hartmann6,
                         D=dimension.Hartmann6(), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Hartmann6()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Zakharov
    ub = bound_X.Zakharov()[1] * cp.ones(dimension.Zakharov(D))
    lb = bound_X.Zakharov()[0] * cp.ones(dimension.Zakharov(D))
    optimizer = APSO_GPU_Optimized(fitness=Zakharov,
                         D=dimension.Zakharov(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Zakharov()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # SumSquares
    ub = bound_X.SumSquares()[1] * cp.ones(dimension.SumSquares(D))
    lb = bound_X.SumSquares()[0] * cp.ones(dimension.SumSquares(D))
    optimizer = APSO_GPU_Optimized(fitness=SumSquares,
                         D=dimension.SumSquares(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.SumSquares()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Alpine
    ub = bound_X.Alpine()[1] * cp.ones(dimension.Alpine(D))
    lb = bound_X.Alpine()[0] * cp.ones(dimension.Alpine(D))
    optimizer = APSO_GPU_Optimized(fitness=Alpine,
                         D=dimension.Alpine(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Alpine()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Michalewicz
    Michalewicz10 = functools.partial(Michalewicz, m=10)
    ub = bound_X.Michalewicz()[1] * cp.ones(dimension.Michalewicz())
    lb = bound_X.Michalewicz()[0] * cp.ones(dimension.Michalewicz())
    optimizer = APSO_GPU_Optimized(fitness=Michalewicz10,
                         D=dimension.Michalewicz(), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Michalewicz(dimension.Michalewicz())
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Exponential
    ub = bound_X.Exponential()[1] * cp.ones(dimension.Exponential(D))
    lb = bound_X.Exponential()[0] * cp.ones(dimension.Exponential(D))
    optimizer = APSO_GPU_Optimized(fitness=Exponential,
                         D=dimension.Exponential(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Exponential()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Schaffer
    ub = bound_X.Schaffer()[1] * cp.ones(dimension.Schaffer())
    lb = bound_X.Schaffer()[0] * cp.ones(dimension.Schaffer())
    optimizer = APSO_GPU_Optimized(fitness=Schaffer,
                         D=dimension.Schaffer(), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Schaffer()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # BentCigar
    ub = bound_X.BentCigar()[1] * cp.ones(dimension.BentCigar(D))
    lb = bound_X.BentCigar()[0] * cp.ones(dimension.BentCigar(D))
    optimizer = APSO_GPU_Optimized(fitness=BentCigar,
                         D=dimension.BentCigar(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.BentCigar()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Bohachevsky1
    ub = bound_X.Bohachevsky1()[1] * cp.ones(dimension.Bohachevsky1())
    lb = bound_X.Bohachevsky1()[0] * cp.ones(dimension.Bohachevsky1())
    optimizer = APSO_GPU_Optimized(fitness=Bohachevsky1,
                         D=dimension.Bohachevsky1(), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Bohachevsky1()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Elliptic
    ub = bound_X.Elliptic()[1] * cp.ones(dimension.Elliptic(D))
    lb = bound_X.Elliptic()[0] * cp.ones(dimension.Elliptic(D))
    optimizer = APSO_GPU_Optimized(fitness=Elliptic,
                         D=dimension.Elliptic(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Elliptic()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # DropWave
    ub = bound_X.DropWave()[1] * cp.ones(dimension.DropWave())
    lb = bound_X.DropWave()[0] * cp.ones(dimension.DropWave())
    optimizer = APSO_GPU_Optimized(fitness=DropWave,
                         D=dimension.DropWave(), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.DropWave()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # CosineMixture
    ub = bound_X.CosineMixture()[1] * cp.ones(dimension.CosineMixture(D))
    lb = bound_X.CosineMixture()[0] * cp.ones(dimension.CosineMixture(D))
    optimizer = APSO_GPU_Optimized(fitness=CosineMixture,
                         D=dimension.CosineMixture(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.CosineMixture(dimension.CosineMixture(D))
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # Ellipsoidal
    ub = bound_X.Ellipsoidal(dimension.Ellipsoidal(D))[1] * cp.ones(dimension.Ellipsoidal(D))
    lb = bound_X.Ellipsoidal(dimension.Ellipsoidal(D))[0] * cp.ones(dimension.Ellipsoidal(D))
    optimizer = APSO_GPU_Optimized(fitness=Ellipsoidal,
                         D=dimension.Ellipsoidal(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.Ellipsoidal()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    item = item + 1
    # LevyandMontalvo1
    ub = bound_X.LevyandMontalvo1()[1] * cp.ones(dimension.LevyandMontalvo1(D))
    lb = bound_X.LevyandMontalvo1()[0] * cp.ones(dimension.LevyandMontalvo1(D))
    optimizer = APSO_GPU_Optimized(fitness=LevyandMontalvo1,
                         D=dimension.LevyandMontalvo1(D), P=P, G=G, ub=ub, lb=lb)
    st = time.time()
    optimizer.opt()
    ed = time.time()
    F_table[t, item] = float(cp.asnumpy(optimizer.gbest_F))
    table.loc['avg', item] += F_table[t, item]
    table.loc['time', item] += ed - st
    table.loc['ideal', item] = ideal_F.LevyandMontalvo1()
    loss_curves[:, item] += cp.asnumpy(optimizer.loss_curve)

    print(f"完成运行 {t + 1}/{run_times}")

# 计算统计结果
loss_curves = loss_curves / run_times
loss_curves = pd.DataFrame(loss_curves)
loss_curves.columns = ['Sphere', 'Rastrigin', 'Ackley', 'Griewank', 'Schwefel P2.22',
                       'Rosenbrock', 'Sehwwefel P2.21', 'Quartic', 'Schwefel P1.2', 'Penalized 1',
                       'Penalized 2', 'Schwefel P2.26', 'Step', 'Kowalik', 'Shekel Foxholes',
                       'Goldstein-Price', 'Shekel 5', 'Branin', 'Hartmann 3', 'Shekel 7',
                       'Shekel 10', 'Six-Hump Camel-Back', 'Hartmann 6', 'Zakharov', 'Sum Squares',
                       'Alpine', 'Michalewicz', 'Exponential', 'Schaffer', 'Bent Cigar',
                       'Bohachevsky 1', 'Elliptic', 'Drop Wave', 'Cosine Mixture', 'Ellipsoidal',
                       'Levy and Montalvo 1']
loss_curves.to_csv('loss_curves(APSO_GPU).csv')

table.loc[['avg', 'time']] = table.loc[['avg', 'time']] / run_times
table.loc['worst'] = F_table.max(axis=0)
table.loc['best'] = F_table.min(axis=0)
table.loc['std'] = F_table.std(axis=0)
table.columns = ['Sphere', 'Rastrigin', 'Ackley', 'Griewank', 'Schwefel P2.22',
                 'Rosenbrock', 'Sehwwefel P2.21', 'Quartic', 'Schwefel P1.2', 'Penalized 1',
                 'Penalized 2', 'Schwefel P2.26', 'Step', 'Kowalik', 'Shekel Foxholes',
                 'Goldstein-Price', 'Shekel 5', 'Branin', 'Hartmann 3', 'Shekel 7',
                 'Shekel 10', 'Six-Hump Camel-Back', 'Hartmann 6', 'Zakharov', 'Sum Squares',
                 'Alpine', 'Michalewicz', 'Exponential', 'Schaffer', 'Bent Cigar',
                 'Bohachevsky 1', 'Elliptic', 'Drop Wave', 'Cosine Mixture', 'Ellipsoidal',
                 'Levy and Montalvo 1']
table.to_csv('table(APSO_GPU).csv')

# 计算总运行时间
total_end_time = time.time()
total_elapsed_time = total_end_time - total_start_time

print("-" * 60)
print("GPU优化完成！结果已保存到CSV文件。")
print(f"总运行时间: {total_elapsed_time:.2f} 秒 ({total_elapsed_time/60:.2f} 分钟)")
print(f"平均每次运行时间: {total_elapsed_time/run_times:.2f} 秒")
print(f"平均每个基准函数时间: {total_elapsed_time/(run_times*36):.2f} 秒")

