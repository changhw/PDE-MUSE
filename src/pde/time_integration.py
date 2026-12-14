"""显式时间积分：经典四阶 Runge-Kutta (RK4) + lax.scan + CFL 估计。

为什么先做 RK4：ideal MHD 是双曲系统（Alfvén 波、快/慢磁声波以有限
速度传播），没有扩散项带来的刚性时，显式 RK4 是最简单可靠的起点；
每步 4 次 RHS 求值，精度 O(dt^4)。以后加电阻/黏性扩散时，显式步长
会被 dt ~ dx^2/nu 卡住，那时再考虑隐式或算子分裂。

状态 y 不限定为单个数组：可以是任意 pytree（tuple / dict / 嵌套结构），
例如波动方程的 (u, du/dt)，或以后 MHD 的 {"rho": ..., "v": ..., "B": ...}。
rhs(t, y) 必须返回与 y 结构完全相同的 dy/dt。
"""
import math

import jax
import jax.numpy as jnp


def rk4_step(rhs, t, y, dt):
    """走一步 RK4：y(t) -> y(t + dt)。

    JAX 写法要点：
    - 纯函数式更新：不原地改 y，而是用 tree_map 对 pytree 的每个叶子
      （每个数组）做 y + a*dt*k，返回新状态。这样 jit 才能编译，
      grad 也才能对整个时间推进求导（以后做伴随/敏感性分析的基础）。
    - tree_map(lambda y_, k_: ..., y, k1) 是"对两个结构相同的 pytree
      逐叶子配对运算"，相当于把标量公式自动推广到整个状态。
    """
    k1 = rhs(t, y)
    k2 = rhs(t + 0.5 * dt, jax.tree_util.tree_map(
        lambda y_, k_: y_ + 0.5 * dt * k_, y, k1))
    k3 = rhs(t + 0.5 * dt, jax.tree_util.tree_map(
        lambda y_, k_: y_ + 0.5 * dt * k_, y, k2))
    k4 = rhs(t + dt, jax.tree_util.tree_map(
        lambda y_, k_: y_ + dt * k_, y, k3))
    return jax.tree_util.tree_map(
        lambda y_, a, b, c, d: y_ + (dt / 6.0) * (a + 2.0 * b + 2.0 * c + d),
        y, k1, k2, k3, k4,
    )


def integrate(rhs, y0, dt, n_steps, t0=0.0):
    """用 RK4 从 t0 推进 n_steps 步，返回 (t_final, y_final)。

    为什么用 lax.scan 而不是 Python for 循环：for 循环在 jit 时会被
    逐步展开进计算图，步数越多图越大、编译越慢；scan 把"一步"编译
    一次，循环本身留在 XLA 里执行，步数再多图也不变大。
    scan 的约定：body(carry, xs) -> (new_carry, output)，carry 是
    跨步传递的状态，这里是 (t, y)。不需要逐步输出时 output 给 None，
    XLA 就不会为中间状态留内存。

    n_steps 是 Python int（jit 时是静态量，决定 scan 长度）；
    dt 可以是普通 float，也可以是被 jit 追踪的标量。
    """
    if n_steps < 0:
        raise ValueError(f"n_steps must be >= 0, got {n_steps}")

    def body(carry, _):
        t, y = carry
        return (t + dt, rk4_step(rhs, t, y, dt)), None

    (t_final, y_final), _ = jax.lax.scan(
        body, (t0, y0), xs=None, length=n_steps)
    return t_final, y_final


def integrate_history(rhs, y0, dt, n_steps, t0=0.0):
    """同 integrate，但返回每一步的 (ts, ys)（不含初值 y0）。

    scan 会自动把每步的 output 沿新的首轴堆叠：ys 的每个叶子形状是
    (n_steps, *该叶子形状)，ts 形状是 (n_steps,)。
    注意内存随步数线性增长，长跑时应改成每隔若干步采样一次，
    这里先给小网格验证和画图用。
    """
    if n_steps < 0:
        raise ValueError(f"n_steps must be >= 0, got {n_steps}")

    def body(carry, _):
        t, y = carry
        y_next = rk4_step(rhs, t, y, dt)
        return (t + dt, y_next), (t + dt, y_next)

    _, (ts, ys) = jax.lax.scan(body, (t0, y0), xs=None, length=n_steps)
    return ts, ys


def cfl_timestep(spacing, speeds, cfl_number=0.5):
    """网格 CFL 估计：dt = C / sum_i |v_i| / dx_i。

    spacing 是各方向网格间距，speeds 是各方向的特征速度
    （标量表示各方向同速，如声速/快磁声速的量级估计）。
    多维时分母取求和是保守的充分条件：波在一个 dt 内跨过的
    "格子数"在所有方向上加起来不超过 C。

    这是 host 端的估计（输入输出都是 Python float）：步长选择通常
    在 jit 外面做，拿全域最大速度代入；MHD 里速度随空间/时间变，
    长跑时要定期用当前状态的最大快磁声速重估。
    速度全为零（无波传播）时返回 inf。
    """
    spacing = tuple(float(dx) for dx in spacing)
    if any(dx <= 0.0 for dx in spacing):
        raise ValueError(f"spacing must be positive, got {spacing}")
    if cfl_number <= 0.0:
        raise ValueError(f"cfl_number must be positive, got {cfl_number}")
    if isinstance(speeds, (int, float)):
        speeds = (float(speeds),) * len(spacing)
    else:
        speeds = tuple(float(v) for v in speeds)
    if len(speeds) != len(spacing):
        raise ValueError(
            f"speeds length {len(speeds)} != spacing length {len(spacing)}")
    rate = sum(abs(v) / dx for v, dx in zip(speeds, spacing))
    if rate == 0.0:
        return math.inf
    return cfl_number / rate


# RK4 对纯振荡模 y' = i*omega*y 的稳定域在虚轴上是 |omega*dt| <= 2*sqrt(2)：
# 放大因子 |R(i*theta)| 在 theta = 2*sqrt(2) 处恰好等于 1，超过就逐步放大。
_RK4_IMAG_LIMIT = 2.0 * math.sqrt(2.0)


def spectral_rk4_dt(grid, speeds, safety=0.9):
    """谱方法 + RK4 的稳定性步长上限（带 safety 安全系数）。

    谱求导能表示的最高波数是 Nyquist 波数 k_max ~ pi/dx，
    平流模的频率最高到 omega_max = sum_i |v_i| * k_max,i
    （波矢与速度各分量同号对齐的最坏情形）。要求 omega_max*dt
    不超过 RK4 的虚轴稳定限 2*sqrt(2)，得 dt 上限如下。

    注意"稳定 != 准确"：贴着上限走，高波数模每步会被明显衰减/相位
    扭曲，只是不会爆。真正算物理时 dt 往往由精度（关心的模的
    omega*dt << 1）决定，比这个上限小得多。
    另外本估计把 Nyquist 波数也算进去，而实数场一阶导数把 Nyquist
    分量置零（见 operators），所以实际有效上限略大，这里偏保守。
    """
    if not (0.0 < safety <= 1.0):
        raise ValueError(f"safety must be in (0, 1], got {safety}")
    speeds = tuple(float(v) for v in speeds)
    k_max = tuple(float(jnp.max(jnp.abs(k))) for k in grid.wavenumbers())
    if len(speeds) != len(k_max):
        raise ValueError(
            f"speeds length {len(speeds)} != grid dimension {len(k_max)}")
    omega_max = sum(abs(v) * km for v, km in zip(speeds, k_max))
    if omega_max == 0.0:
        return math.inf
    return safety * _RK4_IMAG_LIMIT / omega_max
