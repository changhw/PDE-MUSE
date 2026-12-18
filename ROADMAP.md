# Roadmap — JAX tokamak ideal MHD 3D simulator

目标：底层是通用 PDE 求解框架，上层是 ideal MHD 物理，最终到环向几何的 3D tokamak。
每天推进一个小模块，测试通过后 git 提交。

## 通用 PDE 层
- [x] Day 1: 项目骨架 + 周期盒谱微分算子 (grad/div/curl/laplacian)
- [x] Day 2: 时间积分器 (RK4 + scan) 与 CFL 估计
- [x] Day 3: 解析公式输入层 (SymPy -> JAX, 自动微分求导数)
- [x] Day 4: 有限差分一阶导数 (非周期方向, 内点 2nd/4th order)
      + 单边 stencil 边界闭合 (2nd/3rd/4th order 对照)
- [x] Day 5: 边界条件续: ghost point + Dirichlet/Neumann
      (填充阶数对照); 二阶导数算子 (二阶配 ghost / 四阶单边闭合)
- [x] Day 6: 圆柱坐标几何 (R, Z, phi) 度规与算子
      (Haowei 2026-12-16 选定: 环向 phi 傅里叶模 + R-Z 结构化网格;
      数据布局 [n_R, n_Z, n_max+1] 复模系数, grad/div/curl/laplacian
      柱坐标形式, 1/R 度规因子, 守恒形式 (1/R)d_R(R A_R))

## MHD 物理层
- [ ] Ideal MHD 方程 RHS (原始变量, 周期盒)
- [ ] 线性 Alfvén 波验证 (色散关系)
- [ ] Orszag-Tang vortex 验证 (能量守恒)
- [ ] div(B) 清理 / 约束输运讨论与实现
- [ ] 环向平衡: Solov'ev 解析平衡输入
- [ ] 线性化 MHD + 特征值 (kink/tearing 味儿)
- [ ] 非线性 3D 环向运行 + 诊断 (能量, q profile)

## 通用化
- [ ] 把 PDE 系统抽象成可插拔 RHS (同一框架跑 wave / Burgers / MHD)
- [ ] 自动微分应用: 伴随梯度 / 参数敏感性 demo
