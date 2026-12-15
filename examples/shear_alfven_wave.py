"""算例：线性剪切阿尔芬波（仓库前三个模块的第一次拼装）。

物理设置（归一化单位 mu0 = 1）：
- 均匀背景磁场 B0 = B0 * z_hat，均匀密度 rho0，Alfven 速度
  v_A = B0 / sqrt(mu0 * rho0)；这里取 B0 = rho0 = 1，所以 v_A = 1。
- 只保留横向扰动 v_y(z, t) 与 b_y(z, t)（剪切阿尔芬波不可压缩，
  不扰动密度和压强）。线性化 ideal MHD 化简为一对一阶方程：

      d v_y / dt = v_A * d b_y / dz    （动量：J x B0 张力）
      d b_y / dt = v_A * d v_y / dz    （感应：磁力线被流体拖弯）

  两式联立给出波动方程 d^2 v_y/dt^2 = v_A^2 d^2 v_y/dz^2，
  色散关系 omega = k_parallel * v_A。
- 初值 b_y(z, 0) = sin(z)、v_y(z, 0) = 0 的解析解是驻波

      b_y = sin(z) cos(v_A t),   v_y = cos(z) sin(v_A t),

  能量在磁扰动能与动能之间以周期 T = 2*pi/v_A 来回交换，
  四分之一周期时磁扰动完全转成流动。

这个算例拼了哪几块（都是仓库已有模块，没有新物理代码）：
- Day 3 解析层 AnalyticField：初值 sin(z) 用 SymPy 公式给出；
- Day 1 谱算子 derivative：z 方向周期，谱求导对单模精确；
- Day 2 RK4 + lax.scan：时间推进，状态是堆叠的 (v_y, b_y) 数组。

注意这还不是完整的 ideal MHD 求解：方程是手写线性化后的形式，
没有密度/压强方程和非线性项。正式的 MHD RHS 模块按 ROADMAP
在有限差分与柱坐标几何之后；这个算例先证明底层三块能拼出
一个真实的物理结果，并给出可对照的解析解误差。

运行（在仓库根目录）：
    PYTHONPATH=src python examples/shear_alfven_wave.py
"""
import math

import jax.numpy as jnp
import sympy

from pde.analytic import AnalyticField
from pde.grid import PeriodicBox
from pde.operators import derivative
from pde.time_integration import integrate

V_A = 1.0          # Alfven 速度（B0 = rho0 = mu0 = 1）
N_Z = 64           # z 方向格点数；x/y 方向场均匀，只放 4 点占位
N_STEPS = 320      # 一个周期走 320 步，dt = T/320


def main():
    grid = PeriodicBox(shape=(4, 4, N_Z), lengths=(2.0 * math.pi,) * 3)
    _, _, z_grid = grid.meshgrid()

    # 初值：解析公式 sin(z) 经 Day 3 解析层求值到网格上。
    z = sympy.symbols("z")
    b_y0 = AnalyticField(sympy.sin(z), [z])(z_grid)
    v_y0 = jnp.zeros_like(b_y0)
    state0 = jnp.stack([v_y0, b_y0])   # 状态 (v_y, b_y)，分量轴在最前

    def rhs(t, state):
        v_y, b_y = state[0], state[1]
        # 谱导数只沿 z（axis=2）；x/y 方向场是均匀的，导数为零。
        return jnp.stack([
            V_A * derivative(b_y, grid, axis=2),
            V_A * derivative(v_y, grid, axis=2),
        ])

    period = 2.0 * math.pi / V_A
    dt = period / N_STEPS

    # 四分之一周期：磁扰动应完全转成动能，v_y = cos(z)。
    _, state_q = integrate(rhs, state0, dt, N_STEPS // 4)
    # 完整周期：应回到初值。
    _, state_t = integrate(rhs, state0, dt, N_STEPS)

    def energy(state):
        # 单位体积平均的 (动能 + 磁扰动能)，mu0 = rho0 = 1。
        return 0.5 * float(jnp.mean(state[0] ** 2 + state[1] ** 2))

    err_b = float(jnp.max(jnp.abs(state_t[1] - jnp.sin(z_grid))))
    err_v = float(jnp.max(jnp.abs(state_t[0])))
    print(f"剪切阿尔芬波: v_A={V_A}, nz={N_Z}, dt={dt:.5f}, "
          f"周期 T={period:.5f}")
    print(f"  T/4: max|b_y| = {float(jnp.max(jnp.abs(state_q[1]))):.3e}"
          f"（解析值 0），v_y 对 cos(z) 最大误差 "
          f"{float(jnp.max(jnp.abs(state_q[0] - jnp.cos(z_grid)))):.3e}")
    print(f"  T:   b_y 对 sin(z) 最大误差 {err_b:.3e}，"
          f"v_y 最大误差 {err_v:.3e}")
    print(f"  能量 {energy(state0):.12f} -> {energy(state_t):.12f}，"
          f"漂移 {abs(energy(state_t) - energy(state0)):.3e}")


if __name__ == "__main__":
    main()
