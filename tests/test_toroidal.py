"""环向几何骨架验证：傅里叶模布局 + 柱坐标度规算子。

1. 模 <-> 物理变换：系数约定 f = f0 + 2 Re Σ f_n e^{i n φ}
   逐项核对（cos 模给实系数、sin 模给虚系数），往返到机器精度；
   混叠实测：cos(6φ) 在 n_phi=8 采样下冒充 cos(2φ)。
2. grad/div/curl 对解析制造场：R/Z 分量有限差分二阶收敛
   （比值 ~4），φ 分量乘 i n/R 谱精确（误差机器精度、
   与网格无关）——两个方向精度特性不同，一测便知。
3. 离散恒等式 div(curl A) = 0、curl(grad f) = 0 到舍入量级：
   不是因为截断误差小，而是 R/Z 导数算子在不同轴上严格对易、
   度规项逐项抵消。相容离散的标志。
4. 真空环向场 B_φ = B0 R0/R：正确 curl 恒零（守恒形式
   (1/R)∂_R(R B_φ)，R B_φ 为常数）；漏掉度规因子直接算
   ∂_R B_φ 在 R0 处得 -1.515 T/m，假电流约 -1.21 MA/m²，
   加密不减小。复现 2026-12-18 早晨 primer 的数字。
5. laplacian 对解析解二阶收敛；jit 与非 jit 一致；
   网格/形状/采样数非法输入抛错。
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from pde import toroidal
from pde.finite_difference import first_derivative
from pde.toroidal import ToroidalGrid

C = 1.0 + 0.5j  # 复因子：模系数本来就是复数，测试别只测实数特例


def modal_field(grid, n, amplitude):
    """把二维振幅 amplitude(R, Z) 放进第 n 个模，其余模为零。"""
    f = jnp.zeros(grid.shape, dtype=complex)
    return f.at[:, :, n].set(amplitude)


def op_grid(n):
    return ToroidalGrid(R_min=1.0, R_max=2.3, Z_min=-0.65, Z_max=0.65,
                        n_R=n, n_Z=n, n_max=4)


def test_modal_physical_roundtrip_and_coefficients():
    grid = ToroidalGrid(R_min=1.0, R_max=2.3, Z_min=-0.65, Z_max=0.65,
                        n_R=17, n_Z=13, n_max=4)
    R, Z = grid.meshgrid()
    a = jnp.sin(R) * jnp.cos(Z)
    b = jnp.cos(2 * R) * jnp.sin(Z)
    n_phi = 32
    phi = 2 * jnp.pi * jnp.arange(n_phi) / n_phi
    # f = 1.3 + a cos(2φ) + b sin(3φ)
    f_phys = (1.3 + a[:, :, None] * jnp.cos(2 * phi)
              + b[:, :, None] * jnp.sin(3 * phi))

    f_hat = toroidal.from_physical(f_phys, grid)
    # 系数约定逐项核对：cos(2φ) -> f_2 = a/2（实），
    # sin(3φ) = (e^{i3φ} - e^{-i3φ})/(2i) -> f_3 = -i b/2。
    assert abs(complex(f_hat[0, 0, 0]) - 1.3) < 1e-15
    assert float(jnp.max(jnp.abs(f_hat[:, :, 2] - a / 2))) < 1e-15
    assert float(jnp.max(jnp.abs(f_hat[:, :, 3] + 0.5j * b))) < 1e-15
    assert float(jnp.max(jnp.abs(f_hat[:, :, 1]))) < 1e-15
    assert float(jnp.max(jnp.abs(f_hat[:, :, 4]))) < 1e-15

    back = toroidal.to_physical(f_hat, grid, n_phi)
    assert float(jnp.max(jnp.abs(back - f_phys))) < 1e-14
    # 换一个采样数合成，应与解析式在新 φ 点的值一致（谱插值）。
    phi16 = 2 * jnp.pi * jnp.arange(16) / 16
    expect = (1.3 + a[:, :, None] * jnp.cos(2 * phi16)
              + b[:, :, None] * jnp.sin(3 * phi16))
    got = toroidal.to_physical(f_hat, grid, 16)
    assert float(jnp.max(jnp.abs(got - expect))) < 1e-14


def test_aliasing_and_truncation():
    grid = ToroidalGrid(R_min=1.0, R_max=2.0, Z_min=-0.5, Z_max=0.5,
                        n_R=5, n_Z=5, n_max=3)
    # cos(6φ) 用 n_phi=8 采样：6 ≡ -2 (mod 8)，冒充 cos(2φ)，
    # 混叠进 n=2 模，变换不会报错——所以采样数必须自己想清楚。
    phi8 = 2 * np.pi * np.arange(8) / 8
    f8 = jnp.broadcast_to(jnp.cos(6 * jnp.asarray(phi8)), (5, 5, 8))
    f_hat = toroidal.from_physical(f8, grid)
    assert abs(complex(f_hat[0, 0, 2]) - 0.5) < 1e-15
    # n_phi=16 采样能分辨 n=6，但 n_max=3 把它截断掉，
    # 低模干净——截断与混叠是两回事。
    phi16 = 2 * np.pi * np.arange(16) / 16
    f16 = jnp.broadcast_to(jnp.cos(6 * jnp.asarray(phi16)), (5, 5, 16))
    f_hat16 = toroidal.from_physical(f16, grid)
    assert float(jnp.max(jnp.abs(f_hat16))) < 1e-15


def _grad_errors(n, order=2):
    grid = op_grid(n)
    R, Z = [np.asarray(x) for x in grid.meshgrid()]
    amp = np.sin(2 * R) * np.cos(3 * Z) * C
    f_hat = modal_field(grid, 2, jnp.asarray(amp))
    g_R, g_Z, g_phi = toroidal.grad(f_hat, grid, order=order)
    exact = (2 * np.cos(2 * R) * np.cos(3 * Z) * C,
             -3 * np.sin(2 * R) * np.sin(3 * Z) * C,
             2j / R * amp)
    errs = [float(np.max(np.abs(np.asarray(g)[:, :, 2] - e)))
            for g, e in zip((g_R, g_Z, g_phi), exact)]
    # 内点误差（去掉边界行列）：四阶内点模板的精度在这里看，
    # 逐点最大误差被三阶边界闭合主导（Day 4 的老结论）。
    interior = [float(np.max(np.abs(
        np.asarray(g)[1:-1, 1:-1, 2] - e[1:-1, 1:-1])))
        for g, e in zip((g_R, g_Z, g_phi), exact)]
    # 模隔离：输入只有 n=2，其余模输出必须严格为零。
    others = [float(np.max(np.abs(np.asarray(g)[:, :, [0, 1, 3, 4]])))
              for g in (g_R, g_Z, g_phi)]
    return errs, others, interior


def test_grad_convergence_and_phi_exactness():
    errs = [_grad_errors(n)[0] for n in (33, 65, 129)]
    for comp in (0, 1):  # R/Z 分量：有限差分二阶
        ratios = [errs[i][comp] / errs[i + 1][comp] for i in range(2)]
        assert all(3.5 < r < 4.5 for r in ratios), (comp, ratios)
    # φ 分量：乘 i n/R，谱精确，与网格分辨率无关。
    assert all(e[2] < 1e-14 for e in errs), errs
    _, others, _ = _grad_errors(65)
    assert max(others) == 0.0
    # 默认四阶：内点误差比二阶小两个量级以上；逐点最大误差
    # 被三阶边界闭合主导，只小约 17 倍——边界闭合低一阶的
    # 代价在逐点误差上实打实看得见（Day 4 讲过，Gustafsson
    # 的结论说的是 PDE 解的全局误差，不是这里的逐点导数误差）。
    e2, _, i2 = _grad_errors(65, order=2)
    e4, _, i4 = _grad_errors(65, order=4)
    assert i4[0] < i2[0] / 100 and i4[1] < i2[1] / 100, (i2, i4)
    assert e4[0] < e2[0] / 10 and e4[1] < e2[1] / 10, (e2, e4)


def _vector_field(grid):
    """制造向量场（n=1 模），返回模数组与解析 div/curl。"""
    R, Z = [np.asarray(x) for x in grid.meshgrid()]
    A_R = np.sin(2 * R) * np.cos(3 * Z) * C
    A_Z = np.cos(2 * R) * np.sin(3 * Z) * C
    A_phi = np.sin(R) * np.cos(Z) * C
    div_exact = ((np.sin(2 * R) + 2 * R * np.cos(2 * R)) / R
                 * np.cos(3 * Z) * C
                 + 3 * np.cos(2 * R) * np.cos(3 * Z) * C
                 + 1j / R * A_phi)
    curl_exact = (
        1j / R * A_Z + np.sin(R) * np.sin(Z) * C,
        (np.sin(R) + R * np.cos(R)) / R * np.cos(Z) * C - 1j / R * A_R,
        -np.sin(2 * R) * np.sin(3 * Z) * C,
    )
    modal = tuple(modal_field(grid, 1, jnp.asarray(A))
                  for A in (A_R, A_Z, A_phi))
    return modal, div_exact, curl_exact


def test_div_curl_convergence():
    div_errs, curl_errs = [], []
    for n in (33, 65, 129):
        grid = op_grid(n)
        (A_R, A_Z, A_phi), div_exact, curl_exact = _vector_field(grid)
        d = toroidal.div(A_R, A_Z, A_phi, grid, order=2)
        div_errs.append(float(np.max(np.abs(
            np.asarray(d)[:, :, 1] - div_exact))))
        curl = toroidal.curl(A_R, A_Z, A_phi, grid, order=2)
        curl_errs.append([
            float(np.max(np.abs(np.asarray(c)[:, :, 1] - e)))
            for c, e in zip(curl, curl_exact)])
    ratios = [div_errs[i] / div_errs[i + 1] for i in range(2)]
    assert all(3.5 < r < 4.5 for r in ratios), ratios
    for comp in range(3):
        ratios = [curl_errs[i][comp] / curl_errs[i + 1][comp]
                  for i in range(2)]
        assert all(3.5 < r < 4.5 for r in ratios), (comp, ratios)


def test_discrete_vector_identities():
    """div(curl A) 与 curl(grad f) 到舍入量级（默认四阶）。

    截断误差本身是 O(h^3) 量级（边界闭合），恒等式却精确成立：
    ∂_R、∂_Z 算子在不同轴上严格对易，i n/R 度规项逐项抵消。
    这是相容离散的性质，以后 div(B) 清理要靠它。
    """
    grid = op_grid(65)
    (A_R, A_Z, A_phi), _, _ = _vector_field(grid)
    C_R, C_Z, C_phi = toroidal.curl(A_R, A_Z, A_phi, grid)
    d = toroidal.div(C_R, C_Z, C_phi, grid)
    assert float(jnp.max(jnp.abs(d))) < 1e-11

    R, Z = grid.meshgrid()
    f_hat = modal_field(grid, 2, jnp.sin(2 * R) * jnp.cos(3 * Z) * C)
    g_R, g_Z, g_phi = toroidal.grad(f_hat, grid)
    curl_g = toroidal.curl(g_R, g_Z, g_phi, grid)
    for comp in curl_g:
        assert float(jnp.max(jnp.abs(comp))) < 1e-11


def test_vacuum_toroidal_field_no_fake_current():
    """B_φ = B0 R0/R 真空场：正确 curl 恒零，漏度规因子出假电流。"""
    B0, R0 = 2.5, 1.65
    mu0 = 4 * np.pi * 1e-7
    for n_R in (65, 129):
        grid = ToroidalGrid(R_min=1.0, R_max=2.3, Z_min=-0.65, Z_max=0.65,
                            n_R=n_R, n_Z=33, n_max=2)
        R, _ = grid.meshgrid()
        B_phi = modal_field(grid, 0, B0 * R0 / R)
        zeros = jnp.zeros(grid.shape, dtype=complex)
        J_R, J_Z, J_phi = toroidal.curl(zeros, zeros, B_phi, grid)
        # (∇×B)_Z = (1/R)∂_R(R B_φ)：R B_φ 恒为常数，导数恒零
        # （实测严格为 0：B0*R0=4.125 二进制精确，模板求和无舍入）。
        assert float(jnp.max(jnp.abs(J_Z))) < 1e-12
        # (∇×B)_R = -∂_Z B_φ：B_φ 与 Z 无关，但常数列的单边模板
        # 求和有舍入，实测约 2e-14，仍是机器精度量级。
        assert float(jnp.max(jnp.abs(J_R))) < 1e-12
        assert float(jnp.max(jnp.abs(J_phi))) == 0.0
        # 漏掉几何因子直接算 ∂_R B_φ：收敛到 -B0/R0 = -1.515 T/m，
        # 假 J_Z 约 -1.21 MA/m²，加密不减小（两个分辨率都一样）。
        naive = first_derivative(B0 * R0 / grid.R_coords(), grid.dR, axis=0)
        i0 = int(jnp.argmin(jnp.abs(grid.R_coords() - R0)))
        naive_R0 = float(naive[i0])
        assert abs(naive_R0 - (-B0 / R0)) < 0.01
        assert 1.15e6 < abs(naive_R0 / mu0) < 1.27e6


def test_laplacian_convergence():
    # 最大误差在角点（R、Z 两侧都是单边闭合），粗网格上
    # 还没进渐近区（33->65 比值只有 3.3），所以从 65 起测。
    errs = []
    for n in (65, 129, 257):
        grid = op_grid(n)
        R, Z = [np.asarray(x) for x in grid.meshgrid()]
        amp = np.sin(2 * R) * np.cos(3 * Z) * C
        f_hat = modal_field(grid, 2, jnp.asarray(amp))
        lap = toroidal.laplacian(f_hat, grid)  # 默认二阶
        exact = ((-13 - 4 / R ** 2) * amp
                 + 2 / R * np.cos(2 * R) * np.cos(3 * Z) * C)
        errs.append(float(np.max(np.abs(np.asarray(lap)[:, :, 2] - exact))))
    ratios = [errs[i] / errs[i + 1] for i in range(2)]
    assert all(3.5 < r < 4.5 for r in ratios), ratios


def test_jit_consistency():
    grid = op_grid(33)
    (A_R, A_Z, A_phi), _, _ = _vector_field(grid)
    plain = toroidal.curl(A_R, A_Z, A_phi, grid)
    jitted = jax.jit(functools.partial(toroidal.curl, grid=grid))(
        A_R, A_Z, A_phi)
    for a, b in zip(plain, jitted):
        assert float(jnp.max(jnp.abs(a - b))) < 1e-13


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        ToroidalGrid(R_min=0.0, R_max=2.0, Z_min=-0.5, Z_max=0.5,
                     n_R=33, n_Z=33)  # R=0 坐标奇点
    with pytest.raises(ValueError):
        ToroidalGrid(R_min=2.0, R_max=1.0, Z_min=-0.5, Z_max=0.5,
                     n_R=33, n_Z=33)
    grid = op_grid(33)  # n_max=4，至少需要 n_phi=9
    f_hat = jnp.zeros(grid.shape, dtype=complex)
    with pytest.raises(ValueError):
        toroidal.to_physical(f_hat, grid, 8)
    with pytest.raises(ValueError):
        toroidal.from_physical(jnp.zeros((33, 33, 8)), grid)
    with pytest.raises(ValueError):
        toroidal.from_physical(jnp.zeros((33, 33, 16), dtype=complex), grid)
    with pytest.raises(ValueError):
        toroidal.grad(jnp.zeros((33, 33, 3), dtype=complex), grid)
