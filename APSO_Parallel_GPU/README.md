# APSO GPU并行版本

这是自适应粒子群优化（APSO）算法的GPU加速版本，使用CuPy库进行GPU并行计算。

## 文件说明

- `APSO_GPU.py`: GPU版本的APSO类实现
- `benchmark_gpu.py`: GPU版本的基准测试函数
- `main.py`: GPU版本的主程序，运行所有基准测试

## 依赖要求

```bash
pip install cupy-cuda11x  # 根据你的CUDA版本选择，例如cupy-cuda11x或cupy-cuda12x
pip install numpy pandas
```

注意：需要安装与你的CUDA版本匹配的CuPy。如果没有GPU，代码会自动回退到CPU模式（使用numpy）。

## 使用方法

```bash
cd APSO_Parallel_GPU
python main.py
```

## GPU加速优化

1. **向量化计算**: 所有数组操作都在GPU上并行执行
2. **减少数据传输**: 最小化CPU-GPU之间的数据传输
3. **批量处理**: 粒子群的所有粒子同时计算适应度值
4. **内存优化**: 使用CuPy数组，数据始终保持在GPU内存中

## 性能提升

GPU版本相比CPU版本可以获得显著的加速，特别是当：
- 粒子数量较大（P > 100）
- 维度较高（D > 50）
- 迭代次数较多（G > 1000）

## 输出文件

- `loss_curves(APSO_GPU).csv`: 收敛曲线数据
- `table(APSO_GPU).csv`: 统计结果表格（平均值、标准差、最差、最佳等）

## 注意事项

1. 确保你的系统有NVIDIA GPU并安装了CUDA
2. 如果没有GPU，代码会自动使用CPU（numpy），但性能会较慢
3. 首次运行时CuPy可能需要一些时间来初始化GPU




