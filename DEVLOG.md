# Devlog

## 2026-12-14 (Day 1)
- 项目骨架：README / ROADMAP / src/pde / tests，git 仓库初始化。
- 模块：周期盒网格 `PeriodicBox` + 谱微分算子 grad/div/curl/laplacian
  （傅里叶空间乘 i*k，float64）。
- 验证（32^3，f = sin x cos 2y sin 3z）：5 个测试全过；
  d/dx 最大误差 4.2e-15，laplacian 1.9e-13，div(curl v) 最大值 1.4e-14，
  都是机器精度量级，符合谱方法预期。
- 备注：pytest 没装在现有 venv 里，测试是直接调用测试函数跑的；
  以后给项目建自己的 .venv 时一并装上。
- 下一步：RK4 时间积分器 + scan，拿线性平流/波动方程验证。

## 2026-12-14 (Day 2, 晚间定时任务)
- 模块：`src/pde/time_integration.py` — 经典 RK4（状态可为任意 pytree，
  如波动方程 (u, w) 或以后 MHD 的 dict 状态）、`integrate` /
  `integrate_history`（lax.scan 推进）、网格 CFL 估计 `cfl_timestep`
  与谱方法 RK4 稳定上限 `spectral_rk4_dt`（虚轴稳定限 2*sqrt(2)）。
- 验证（新增 7 个测试，全量 49 个全过，含 PR #2 合入的向量恒等式测试）：
  三维平流 16^3、dt=0.01 推到 t=1，最大误差 3.3e-9；
  波动方程 c=1.5、dt=0.005 推到 t=0.5，u 最大误差 5.1e-9，
  能量相对漂移 6.8e-10；衰减 ODE 收敛阶实测误差比 16.9 / 16.4
  （四阶预期 16）；谱稳定上限（32 格、v=1、safety=0.9）dt=0.1591，
  sin(15x) 模 50 步后衰减到 6.2e-15（稳定但高波数被阻尼），
  2 倍上限则 5 步放大到 1.7e7，验证了上限的意义。
- 备注：本地仓库在本次运行期间合入了 PR #2（Nyquist 处理 + NRL
  向量恒等式，本地 50ee1c5 / GitHub db1a922），本模块在此基础上
  完成；推送前逐文件核对 blob 与远程一致（operators.py 仅多一处
  实数场约定注释），不会覆盖 PR #2。
- Commit：本地 a756bd9，GitHub d647323（本条哈希补记为其后的小提交）。
- 下一步：解析公式输入层（SymPy -> JAX，自动微分求导数）。
