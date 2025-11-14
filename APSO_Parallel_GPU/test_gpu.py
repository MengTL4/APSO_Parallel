# -*- coding: utf-8 -*-
"""
简单的GPU版本测试脚本
用于验证GPU加速是否正常工作
"""

import time
import sys
import os

# 添加父目录到路径
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import cupy as cp
import numpy as np

from APSO_GPU import APSO_GPU
from benchmark_gpu import Sphere, Rastrigin, Ackley
from CEC import dimension, bound_X

def test_gpu_apso():
    """测试GPU版本的APSO"""
    print("=" * 50)
    print("GPU版本APSO测试")
    print("=" * 50)
    
    # 检查GPU是否可用
    try:
        cp.cuda.Device(0).use()
        gpu_name = cp.cuda.runtime.getDeviceProperties(0)['name'].decode('utf-8')
        print(f"✓ 检测到GPU: {gpu_name}")
    except:
        print("✗ 未检测到GPU，将使用CPU模式")
        import numpy as cp
    
    # 测试参数
    D = 30
    P = 50
    G = 100
    
    # 测试Sphere函数
    print("\n测试Sphere函数...")
    ub = bound_X.Sphere()[1] * cp.ones(dimension.Sphere(D))
    lb = bound_X.Sphere()[0] * cp.ones(dimension.Sphere(D))
    
    optimizer = APSO_GPU(fitness=Sphere,
                         D=dimension.Sphere(D), P=P, G=G, ub=ub, lb=lb)
    
    start_time = time.time()
    optimizer.opt()
    elapsed_time = time.time() - start_time
    
    best_fitness = float(cp.asnumpy(optimizer.gbest_F))
    print(f"  最佳适应度值: {best_fitness:.6e}")
    print(f"  运行时间: {elapsed_time:.4f} 秒")
    print(f"  平均每次迭代: {elapsed_time/G*1000:.2f} 毫秒")
    
    # 测试Rastrigin函数
    print("\n测试Rastrigin函数...")
    ub = bound_X.Rastrigin()[1] * cp.ones(dimension.Rastrigin(D))
    lb = bound_X.Rastrigin()[0] * cp.ones(dimension.Rastrigin(D))
    
    optimizer = APSO_GPU(fitness=Rastrigin,
                         D=dimension.Rastrigin(D), P=P, G=G, ub=ub, lb=lb)
    
    start_time = time.time()
    optimizer.opt()
    elapsed_time = time.time() - start_time
    
    best_fitness = float(cp.asnumpy(optimizer.gbest_F))
    print(f"  最佳适应度值: {best_fitness:.6e}")
    print(f"  运行时间: {elapsed_time:.4f} 秒")
    print(f"  平均每次迭代: {elapsed_time/G*1000:.2f} 毫秒")
    
    # 测试Ackley函数
    print("\n测试Ackley函数...")
    ub = bound_X.Ackley()[1] * cp.ones(dimension.Ackley(D))
    lb = bound_X.Ackley()[0] * cp.ones(dimension.Ackley(D))
    
    optimizer = APSO_GPU(fitness=Ackley,
                         D=dimension.Ackley(D), P=P, G=G, ub=ub, lb=lb)
    
    start_time = time.time()
    optimizer.opt()
    elapsed_time = time.time() - start_time
    
    best_fitness = float(cp.asnumpy(optimizer.gbest_F))
    print(f"  最佳适应度值: {best_fitness:.6e}")
    print(f"  运行时间: {elapsed_time:.4f} 秒")
    print(f"  平均每次迭代: {elapsed_time/G*1000:.2f} 毫秒")
    
    print("\n" + "=" * 50)
    print("测试完成！")
    print("=" * 50)

if __name__ == "__main__":
    test_gpu_apso()




