"""RK4 + scan + CFL 验证：三个有解析解的问题 + 稳定性边界。

1. 线性平流 u_t + v·grad u = 0（谱求导 + RK4）：解析解是初值平移。
2. 波动方程 u_tt = c^2 laplacian u 写成一阶系统 (u, w)：驻波解析解
   + 能量守恒检查。这正是以后 MHD 把方程写成 dy/dt = RHS(y) 的形态。
3. 标量 ODE 衰减：测 RK4 的四阶收敛（dt 减半，误差应约变 1/16）。
另外测 pytree 状态、scan 与 Python 循环等价、jit 后结果不变，
以及 CFL 公式和"超过谱稳定上限真的会爆"。
"""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pde.grid import PeriodicBox
from pde.operators import derivative, grad, laplacian
from pde.time_integration import (
    cfl_timestep,
    integrate,
    integrate_history,
    rk4_step,
    spectral_rk4_dt,
)

GRID = PeriodicBox(shape=(16, 16, 16), lengths=(2 * np.pi,) * 3)
X, Y, Z = GRID.meshgrid()
F = jnp.sin(X) * jnp.cos(2 * Y) * jnp.sin(3 * Z)


def max_err(a, b):
    return float(jnp.max(jnp.abs(a - b)))


def test_advection_3d():
    v = (1.0, 0.5, -0.25)
    def rhs(t, u):
        return -sum(v[i] * derivative(u, GRID, axis=i) for i in range(3))
    t_final, u = integrate(rhs, F, dt=0.01, n_steps=100)
    assert float(t_final) == pytest.approx(1.0)
    # 解析解：f(x - vx t, y - vy t, z - vz t)，t = 1
    exact = (jnp.sin(X - v[0]) * jnp.cos(2 * (Y - v[1]))
             * jnp.sin(3 * (Z - v[2])))
    assert max_err(u, exact) < 1e-6


def test_wave_equation_and_energy():
    c = 1.5
    omega = c * math.sqrt(14.0)  # laplacian F = -(1+4+9) F
    def rhs(t, state):
        u, w = state
        return (w, c**2 * laplacian(u, GRID))
    def energy(state):
        u, w = state
        return 0.5 * float(jnp.mean(w**2 + c**2 * jnp.sum(grad(u, GRID)**2, axis=0)))
    state0 = (F, jnp.zeros_like(F))
    _, (u, w) = integrate(rhs, state0, dt=0.005, n_steps=100)  # t = 0.5
    assert max_err(u, math.cos(omega * 0.5) * F) < 1e-6
    assert max_err(w, -omega * math.sin(omega * 0.5) * F) < 1e-5
    assert abs(energy((u, w)) / energy(state0) - 1.0) < 1e-6


def test_rk4_fourth_order_convergence():
    rhs = lambda t, y: -1.3 * y
    exact = math.exp(-1.3)
    errors = []
    for dt in (0.1, 0.05, 0.025):
        _, y = integrate(rhs, jnp.array(1.0), dt=dt, n_steps=round(1.0 / dt))
        errors.append(abs(float(y) - exact))
    # 四阶：dt 减半误差约变 1/16，允许预渐近区间的偏差
    for coarse, fine in zip(errors, errors[1:]):
        assert 12.0 < coarse / fine < 20.0


def test_pytree_state_and_history():
    # dict 状态：耦合振子 a' = b, b' = -a，解析解 a = cos t, b = -sin t
    rhs = lambda t, s: {"a": s["b"], "b": -s["a"]}
    ts, ys = integrate_history(rhs, {"a": jnp.array(1.0), "b": jnp.array(0.0)},
                               dt=0.01, n_steps=50)
    assert ts.shape == (50,) and ys["a"].shape == (50,)
    assert float(ts[-1]) == pytest.approx(0.5)
    assert max_err(ys["a"], jnp.cos(ts)) < 1e-8
    assert max_err(ys["b"], -jnp.sin(ts)) < 1e-8


def test_scan_matches_python_loop_and_jit():
    rhs = lambda t, u: -derivative(u, GRID, axis=0)
    _, u_scan = integrate(rhs, F, dt=0.02, n_steps=10)
    u_loop, t = F, 0.0
    for _ in range(10):
        u_loop = rk4_step(rhs, t, u_loop, 0.02)
        t += 0.02
    assert max_err(u_scan, u_loop) < 1e-13
    # jit 整个推进：grid 作为闭包常量被烘进计算图，n_steps 是静态量
    u_jit = jax.jit(lambda u: integrate(rhs, u, dt=0.02, n_steps=10)[1])(F)
    assert max_err(u_jit, u_scan) < 1e-13


def test_cfl_timestep_formula():
    # 0.5 / (|1|/0.1 + |-2|/0.2 + 0) = 0.5 / 20
    assert cfl_timestep((0.1, 0.2, 0.5), (1.0, -2.0, 0.0)) == pytest.approx(0.025)
    # 标量速度 = 各方向同速
    assert cfl_timestep((0.1, 0.1), 2.0, cfl_number=1.0) == pytest.approx(0.025)
    assert cfl_timestep((0.1, 0.2), (0.0, 0.0)) == math.inf
    with pytest.raises(ValueError):
        cfl_timestep((0.1, -0.2), (1.0, 1.0))
    with pytest.raises(ValueError):
        cfl_timestep((0.1, 0.2), (1.0,))


def test_spectral_rk4_dt_and_stability_boundary():
    grid = PeriodicBox(shape=(32, 4, 4), lengths=(2 * np.pi,) * 3)
    # k_max,x = 16，dt 上限 = safety * 2*sqrt(2) / (1*16)
    dt_stable = spectral_rk4_dt(grid, (1.0, 0.0, 0.0), safety=0.9)
    assert dt_stable == pytest.approx(0.9 * 2 * math.sqrt(2) / 16)
    assert spectral_rk4_dt(grid, (0.0, 0.0, 0.0)) == math.inf

    # 接近 Nyquist 的模 sin(15x) 以速度 1 平流：omega = 15
    x, _, _ = grid.meshgrid()
    u0 = jnp.sin(15 * x)
    rhs = lambda t, u: -derivative(u, grid, axis=0)
    _, u = integrate(rhs, u0, dt=dt_stable, n_steps=50)
    assert float(jnp.max(jnp.abs(u))) <= 1.0  # 稳定（但高波数模会被衰减）
    # 两倍于无安全系数的上限：放大因子 > 1，几步就明显爆掉
    dt_unstable = 2.0 * spectral_rk4_dt(grid, (1.0, 0.0, 0.0), safety=1.0)
    _, u_bad = integrate(rhs, u0, dt=dt_unstable, n_steps=5)
    assert float(jnp.max(jnp.abs(u_bad))) > 100.0
