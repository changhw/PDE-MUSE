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
