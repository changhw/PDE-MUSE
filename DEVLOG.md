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

## 2026-12-15 (Day 3, 晚间定时任务)
- 模块：`src/pde/analytic.py` — 解析公式输入层。`AnalyticField`
  把 SymPy 表达式（或字符串公式）经 `lambdify(modules="jax")`
  转成 JAX 函数：网格求值、gradient / partial / hessian /
  laplacian 全部走自动微分（单点 grad + vmap 拍平网格），
  参数带默认值且调用时可覆盖，`parameter_gradient` 给参数敏感性；
  `AnalyticVectorField` 给向量场的 jacobian / divergence / curl
  （笛卡尔式普通偏导，带度规的版本留给几何层）。
- 验证（新增 9 个测试，全量 41 个全过）：对
  f = a*sin(x)*exp(-y^2/2) + sqrt(z^2+k)，AD 梯度对 SymPy 符号
  导数最大差 2.2e-16，拉普拉斯 8.9e-16，df/da 差 0；
  周期函数上 AD 梯度对 Day 1 谱梯度差 9.4e-15、拉普拉斯差
  1.4e-13；B = curl A 时 div B 最大值 4.4e-16；
  椭圆截面 psi(R, Z) 磁轴处梯度为 0、外侧 dpsi/dR 与手算 0.72 一致。
- 备注：给现有 venv 补装了 sympy 1.14.0；README 测试命令补上
  PYTHONPATH=src（此前照抄跑不通）。
- Commit：本地 9f4584a，GitHub ce96f75（本条哈希补记为其后的小提交）。
- 下一步：有限差分算子（非周期方向 2nd/4th order）+ 边界条件。

## 2026-12-15 (算例, Haowei 要求加入仓库)
- 算例：`examples/shear_alfven_wave.py` — 线性剪切阿尔芬波，
  Day 1 谱导数 + Day 2 RK4/scan + Day 3 解析层初值 b_y = sin(z)
  的第一次拼装。B0 沿 z、rho0 = mu0 = 1、v_A = 1，nz = 64，
  一个周期 320 步。结果：T/4 时 max|b_y| = 1.9e-9（磁能全转
  动能），T 时 b_y 对解析解最大误差 1.3e-10、v_y 7.8e-9，
  能量漂移 6.4e-11。方程仍是手写线性化形式，正式 MHD RHS
  模块按路线图在后面。

## 2026-12-16 (Day 4, 晚间定时任务)
- 模块：`src/pde/finite_difference.py` — 非周期方向一阶导数。
  内点中心差分二阶/四阶（四阶在 i=1、i=n-2 用四阶偏置模板），
  边界单边 stencil 闭合可选二/三/四阶，默认内点阶数减一
  （四阶内点配三阶闭合）；ghost point + Dirichlet/Neumann
  按 Haowei 选定的顺序放后面，路线图已拆成下一项。
- 验证（新增 8 个测试，全量 49 个全过）：f = e^x 于 [0,1]，
  N=65→513 加密，内点误差比二阶 ~3.95、四阶 ~15.8；
  左边界单边二/三/四阶误差比 ~4.0/8.0/16.1，N=257 时绝对误差
  5.1e-6 / 1.5e-8 / 4.7e-11，复现今早手算数字。四阶内点 +
  三阶闭合的逐点最大误差只有三阶收敛（比 ~7.95，边界主导），
  与 Gustafsson 的 PDE 解全局精度结论不矛盾，测试注释里写明。
  三维非周期盒三轴求导误差 <1e-4；平流高斯脉冲推进 t=0.5
  最大误差 1.6e-3、峰值保持 0.99996，出流单边闭合稳定；
  jit 与非 jit 差 5.6e-14（融合重排求和顺序）。
- Commit：本地 5089b66，GitHub 0184c62（本条哈希补记为其后的小提交）。
- 下一步：ghost point + Dirichlet/Neumann 边界条件 + 二阶导数算子，
  或按路线图进入圆柱坐标几何。

## 2026-12-17 (Day 5, 晚间定时任务)
- 模块：`src/pde/boundary.py` — ghost point 边界条件
  （节点中心约定）：`fill_ghost` 支持 Dirichlet 奇反射、
  Neumann 偶反射（填充阶数可切换，一阶只作对照）、周期 wrap，
  bc 值可沿边界面变化（广播）；`enforce_dirichlet` 强制
  边界节点值。`finite_difference.second_derivative` —
  二阶内点模板 + ghost（Neumann 边界 Laplacian 靠它）或
  单边闭合；四阶内点 + 偏置/单边六点闭合（系数有理数精确
  解出），四阶拒绝 Dirichlet/Neumann 反射 ghost（精度不够，
  名义四阶名不副实），周期 bc 可 wrap。
- 验证（新增 9 个测试，全量 58 个全过）：ghost 值误差阶
  Neumann 二阶填充比值 ~8、一阶与 Dirichlet ~4；
  1D Poisson 左 Neumann 右 Dirichlet：一阶填充全局误差比值
  2.00（O(h)）、二阶填充 4.00（O(h^2)），N=129 时
  9.7e-3 对 1.3e-5（差约 770 倍）——边界条件差一阶，
  整个解差一阶；cos(pi x) 边界 Laplacian 一阶填充收敛到
  真值一半 -pi^2/2、二阶填充误差比值 ~4；Dirichlet ghost
  Laplacian 恒为零的坑实测钉住；热方程双端绝缘 cos 模
  衰减对解析解、总热量守恒到 1e-10 内；二阶导数 e^x
  二阶比值 ~4、四阶粗网格比值 ~16，N=513 四阶误差停在
  约 7e-10 舍入地板（单边闭合系数和约 53/h^2 放大舍入）。
- 备注：组装 Poisson 矩阵时踩了两个坑并写进测试注释——
  vmap 探单位向量得到的是矩阵的列（要转置）；非齐次 bc
  让算子变仿射，探矩阵须用齐次 bc、常数项移右端。
- Commit：本地 8f94ae4，GitHub 321a7d0（本条哈希补记为其后的小提交）。
- 下一步：圆柱坐标几何 (R, Z, phi)：环向傅里叶 + R-Z 网格
  的度规与算子（grad/div/curl 的圆柱形式），或先做
  ideal MHD RHS 周期盒版。

## 2026-12-18 (Day 6, 晚间定时任务)
- 模块：`src/pde/toroidal.py` — 环向几何骨架（Haowei 选定顺序：
  先傅里叶 + R-Z 网格与数据布局，再 1/R 度规算子）。
  `ToroidalGrid`：R-Z 结构化均匀网格（节点中心 collocated）
  + 环向模 n=0..n_max；模空间场形状 (n_R, n_Z, n_max+1)
  复系数，约定 f = f_0 + 2 Re Σ f_n e^{i n φ}，负模不存；
  向量分量顺序 (R, Z, φ)。`to_physical`/`from_physical`
  用 rfft/irfft 互转，n_phi < 2 n_max+1 直接抛错（防混叠）。
  grad/div/curl/laplacian 按 NRL 柱坐标公式（r,φ,z 换记号
  并对齐分量顺序），∂_φ 在模空间乘 i n，(1/R)∂_R(R A_R)
  按守恒形式字面实现、不展开；laplacian 用紧致二阶导数拼，
  不写 div∘grad（宽模板棋盘模，注释里写明）。
- 验证（新增 9 个测试，全量 67 个全过）：模<->物理往返与
  系数约定（cos 模实系数、sin 模虚系数）误差 <1e-14；
  cos(6φ) 在 n_phi=8 采样下混叠成 n=2 模（系数 0.5），
  n_phi=16 时被 n_max=3 截断、低模干净。制造场 grad/div/curl
  二阶收敛比值约 4.0（N=33->129，div 误差 1.1e-2 -> 6.9e-4）；
  φ 分量乘 i n/R 谱精确、误差为 0，与网格无关；四阶内点
  误差比二阶小约 3000 倍，逐点最大被三阶边界闭合主导
  只小约 17 倍。离散恒等式 div(curl A)、curl(grad f)
  最大值 3.3e-12 / 1.3e-12（算子对易 + 度规项抵消，
  不是截断误差小）。真空环向场 B_φ=2.5*1.65/R：正确
  curl 的 Z 分量严格为 0，漏度规因子算 ∂_R B_φ 在 R0 处
  -1.515 T/m、假 J_Z 约 -1.21 MA/m²，65/129 两分辨率
  都不减小，复现今早 primer 数字。laplacian 二阶比值
  3.7/3.9（角点闭合，粗网格未进渐近区，注释写明）。
- Commit：本地 28f9679，GitHub 56e3cae（本条哈希补记为其后的小提交）。
- 下一步：ideal MHD 方程 RHS（原始变量，周期盒），
  或先把环向几何与解析平衡（Solov'ev）接上。
