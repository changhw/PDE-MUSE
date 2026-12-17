"""有限差分 + 单边边界闭合验证：收敛阶是唯一的判据。

1. 多项式精确性：m 点模板对 m-1 次多项式精确，一眼查系数符号。
2. f = e^x 于 [0, 1]，N = 65/129/257/513 逐次加密：
   内点二阶/四阶、边界单边二/三/四阶分别测误差比
   （h 减半，p 阶格式误差应变 1/2^p）。
3. 全局最大误差：四阶内点 + 三阶闭合的逐点最大误差只有三阶
   （边界点主导）——Gustafsson 的"低一阶闭合保全局精度"说的是
   PDE 解误差，不是导数逐点误差，这里把区别测出来。
4. 三维非周期盒上沿每个轴求导（moveaxis 逻辑对不对）。
5. jit 后结果不变、grad 能穿过算子（以后做伴随/敏感性要用）。
6. 平流方程冒烟测试：高斯脉冲在非周期域上推进，
   单边闭合在出流边界不激发不稳定。
"""
import functools

import jax
import jax.numpy as jnp
import pytest

from pde.finite_difference import first_derivative, second_derivative
from pde.time_integration import integrate

NS = (65, 129, 257, 513)


def exp_errors(order, boundary_order):
    """e^x 在各 N 下的 (左边界误差, 内点最大误差, 全局最大误差)。"""
    rows = []
    for n in NS:
        x = jnp.linspace(0.0, 1.0, n)
        h = 1.0 / (n - 1)
        d = first_derivative(jnp.exp(x), h, order=order,
                             boundary_order=boundary_order)
        err = jnp.abs(d - jnp.exp(x))
        rows.append((float(err[0]), float(jnp.max(err[2:-2])),
                     float(jnp.max(err))))
    return rows


def ratios(rows, col):
    return [rows[i][col] / rows[i + 1][col] for i in range(len(rows) - 1)]


def test_polynomial_exactness():
    x = jnp.linspace(0.0, 1.0, 51)
    h = 1.0 / 50
    # 三次多项式：四阶内点 + 三阶闭合处处精确（机器精度）。
    d = first_derivative(x**3, h, order=4, boundary_order=3)
    assert float(jnp.max(jnp.abs(d - 3 * x**2))) < 1e-12
    # 四次多项式：四阶闭合仍精确，三阶闭合在边界露馅（误差 ~5e-5）。
    d4 = first_derivative(x**4, h, order=4, boundary_order=4)
    assert float(jnp.max(jnp.abs(d4 - 4 * x**3))) < 1e-12
    d3 = first_derivative(x**4, h, order=4, boundary_order=3)
    assert float(jnp.max(jnp.abs(d3 - 4 * x**3))) > 1e-6


def test_interior_convergence():
    for order, expected in ((2, 4.0), (4, 16.0)):
        rows = exp_errors(order, boundary_order=4)
        for r in ratios(rows, col=1)[:2]:  # 最细一档开始碰舍入底
            assert r == pytest.approx(expected, rel=0.1)


def test_one_sided_boundary_convergence():
    # 单边二/三/四阶：左边界误差比应为 4 / 8 / 16。
    for boundary_order, expected in ((2, 4.0), (3, 8.0), (4, 16.0)):
        rows = exp_errors(order=4, boundary_order=boundary_order)
        for r in ratios(rows, col=0):
            assert r == pytest.approx(expected, rel=0.1)
    # N=257 的绝对值（2026-12-16 上午手算实测的复现）：
    # 二阶 5.1e-6、三阶 1.5e-8、四阶 4.7e-11。
    for boundary_order, ref in ((2, 5.1e-6), (3, 1.5e-8), (4, 4.7e-11)):
        rows = exp_errors(order=4, boundary_order=boundary_order)
        assert rows[2][0] == pytest.approx(ref, rel=0.1)


def test_global_max_error_boundary_dominated():
    # 四阶内点 + 三阶闭合：逐点最大误差三阶收敛（比 ~8），
    # 换四阶闭合才 ~16。这不与 Gustafsson 矛盾——他说的是
    # 双曲 PDE 解的全局误差，边界导数误差会被传播/衰减稀释。
    rows3 = exp_errors(order=4, boundary_order=3)
    for r in ratios(rows3, col=2):
        assert r == pytest.approx(8.0, rel=0.1)
    rows4 = exp_errors(order=4, boundary_order=4)
    for r in ratios(rows4, col=2)[:2]:
        assert r == pytest.approx(16.0, rel=0.1)


def test_3d_axes():
    # 非周期盒 [0,1]x[0,2]x[-1,1]，f = e^x sin(y) cos(2z)。
    nx, ny, nz = 65, 97, 81
    x = jnp.linspace(0.0, 1.0, nx)
    y = jnp.linspace(0.0, 2.0, ny)
    z = jnp.linspace(-1.0, 1.0, nz)
    X, Y, Z = jnp.meshgrid(x, y, z, indexing="ij")
    f = jnp.exp(X) * jnp.sin(Y) * jnp.cos(2 * Z)
    exact = [f,
             jnp.exp(X) * jnp.cos(Y) * jnp.cos(2 * Z),
             -2 * jnp.exp(X) * jnp.sin(Y) * jnp.sin(2 * Z)]
    for axis, h in enumerate((1.0 / (nx - 1), 2.0 / (ny - 1),
                              2.0 / (nz - 1))):
        d = first_derivative(f, h, axis=axis, order=4)
        # 默认三阶闭合，h~1/64，边界误差量级 h^3 ~ 4e-6。
        assert float(jnp.max(jnp.abs(d - exact[axis]))) < 1e-4


def test_jit_and_grad():
    x = jnp.linspace(0.0, 1.0, 129)
    f = jnp.exp(x)
    # order 是 Python int，jit 时用 partial 固定成编译期常量。
    jitted = jax.jit(functools.partial(first_derivative, order=4))
    d = jitted(f, 1.0 / 128)
    ref = first_derivative(f, 1.0 / 128, order=4)
    # 不要求逐位相等：jit 融合会重排边界模板的求和顺序，
    # 舍入差 ~5e-14，远小于截断误差即可。
    assert float(jnp.max(jnp.abs(d - ref))) < 1e-12
    # 算子是线性的，grad 应给出转置算子作用的结果；只查有限且非零，
    # 转置的解析形式留给伴随模块。
    g = jax.grad(lambda u: jnp.sum(first_derivative(u, 1.0 / 128) ** 2))(f)
    assert bool(jnp.all(jnp.isfinite(g))) and float(jnp.max(jnp.abs(g))) > 0


def test_advection_outflow_smoke():
    # u_t + u_x = 0，高斯脉冲从 x=0.6 推进到 1.1（域 [0,2]）。
    # 左边界是入流但脉冲远离它、场值 ~0；右边界单边闭合做出流。
    n = 201
    x = jnp.linspace(0.0, 2.0, n)
    h = 2.0 / (n - 1)
    u0 = jnp.exp(-((x - 0.6) / 0.08) ** 2)
    rhs = lambda t, u: -first_derivative(u, h, order=4)
    _, u = integrate(rhs, u0, dt=0.004, n_steps=125)  # t = 0.5, CFL 0.4
    exact = jnp.exp(-((x - 1.1) / 0.08) ** 2)
    assert float(jnp.max(jnp.abs(u - exact))) < 5e-3
    assert float(jnp.max(u)) == pytest.approx(1.0, abs=1e-2)


def test_invalid_arguments():
    f = jnp.ones(16)
    with pytest.raises(ValueError):
        first_derivative(f, 0.1, order=3)
    with pytest.raises(ValueError):
        first_derivative(f, 0.1, boundary_order=5)
    with pytest.raises(ValueError):
        first_derivative(jnp.ones(4), 0.1, order=4)


def test_second_derivative_convergence_orders():
    """f = e^x（f'' = e^x）：二阶格式全局最大误差比值 ~4；
    四阶格式在舍入地板之上比值 ~16。注意四阶单边闭合系数
    绝对值之和约 53/h^2，N=513 时边界误差已触到 float64
    舍入地板（约 2e-10）不再下降——系数放大噪声的实测，
    所以四阶只测到 N=257 的比值，并单独断言地板量级。"""
    errs2 = []
    for n in NS:
        x = jnp.linspace(0.0, 1.0, n)
        h = 1.0 / (n - 1)
        f = jnp.exp(x)
        errs2.append(float(jnp.max(jnp.abs(
            second_derivative(f, h, order=2) - f))))
    ratios2 = [errs2[i] / errs2[i + 1] for i in range(len(NS) - 1)]
    assert all(abs(r / 4 - 1) < 0.05 for r in ratios2), ratios2
    # 四阶在粗网格段测收敛（细了就撞舍入地板，见下）
    errs4 = []
    for n in (17, 33, 65, 129):
        x = jnp.linspace(0.0, 1.0, n)
        h = 1.0 / (n - 1)
        f = jnp.exp(x)
        errs4.append(float(jnp.max(jnp.abs(
            second_derivative(f, h, order=4) - f))))
    ratios4 = [errs4[i] / errs4[i + 1] for i in range(3)]
    assert all(abs(r / 16 - 1) < 0.1 for r in ratios4), ratios4
    # N=513：截断误差本应 ~5e-11，实测停在约 7e-10 的舍入地板
    x = jnp.linspace(0.0, 1.0, 513)
    f = jnp.exp(x)
    floor = float(jnp.max(jnp.abs(second_derivative(f, 1.0 / 512, order=4) - f)))
    assert floor < 2e-9


def test_second_derivative_periodic_order4_and_bc_guard():
    """周期 bc + 四阶：模板处处中心差分，sin 的二阶导数误差
    纯四阶；非周期 bc + 四阶应报错（反射 ghost 精度不够）。"""
    errs = []
    for n in (64, 128, 256):
        x = jnp.linspace(0.0, 2 * jnp.pi, n, endpoint=False)
        h = 2 * jnp.pi / n
        d = second_derivative(jnp.sin(x), h, order=4,
                              bc_left=("periodic",), bc_right=("periodic",))
        errs.append(float(jnp.max(jnp.abs(d + jnp.sin(x)))))
    ratios = [errs[i] / errs[i + 1] for i in range(2)]
    assert all(abs(r / 16 - 1) < 0.05 for r in ratios), ratios
    with pytest.raises(ValueError):
        second_derivative(jnp.ones(16), 0.1, order=4,
                          bc_left=("neumann", 0.0), bc_right=("neumann", 0.0))
