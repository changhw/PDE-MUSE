"""Ghost point 边界条件验证：填充阶数决定全局阶数。

1. Ghost 值本身的误差阶：Neumann 二阶填充 O(h^3)、
   一阶填充与 Dirichlet 奇反射 O(h^2)（f = e^x 实测比值）。
2. 1D Poisson（左 Neumann、右 Dirichlet）：一阶填充全局
   O(h)、二阶填充 O(h^2)——边界条件差一阶，整个解差一阶。
   组装矩阵的方法本身也是教学点：算子是函数，
   用 vmap 探单位向量得到矩阵的列（堆起来要转置）；
   且非齐次 bc 让算子变成仿射的，探矩阵必须用齐次 bc，
   常数项移到右端。
3. Neumann 边界点 Laplacian：一阶填充收敛到真值的一半
   （截断误差 O(1) 不消失），二阶填充 O(h^2) 收敛。
4. Dirichlet ghost 代入 Laplacian 恒为零（奇反射反对称），
   把这个坑测出来钉在墙上，免得以后误用。
5. 热方程 + 双端绝缘（Neumann 0）：cos 模衰减率对解析解，
   且总热量（节点值之和）守恒到机器精度——Neumann ghost
   让离散 Laplacian 行和为零，常数向量在零空间里。
6. 二维 axis 与沿面变化的 bc 值（广播对齐）、width=2 周期 wrap。
"""
import jax
import jax.numpy as jnp
import numpy as np

from pde.boundary import enforce_dirichlet, fill_ghost
from pde.finite_difference import second_derivative
from pde.time_integration import integrate

NS = (65, 129, 257)


def test_ghost_value_error_orders():
    """f = e^x，左边界 ghost 值误差：二阶 Neumann 比值 ~8，
    一阶 Neumann 与 Dirichlet 比值 ~4。"""
    errs = {"neu2": [], "neu1": [], "dir": []}
    for n in NS:
        x = jnp.linspace(0.0, 1.0, n)
        h = 1.0 / (n - 1)
        f = jnp.exp(x)
        true = float(jnp.exp(-h))
        errs["neu2"].append(abs(float(
            fill_ghost(f, h, ("neumann", 1.0), ("periodic",))[0]) - true))
        errs["neu1"].append(abs(float(
            fill_ghost(f, h, ("neumann", 1.0), ("periodic",),
                       neumann_order=1)[0]) - true))
        errs["dir"].append(abs(float(
            fill_ghost(f, h, ("dirichlet", 1.0), ("periodic",))[0]) - true))
    for key, expect in (("neu2", 8.0), ("neu1", 4.0), ("dir", 4.0)):
        ratios = [errs[key][i] / errs[key][i + 1] for i in range(len(NS) - 1)]
        assert all(abs(r / expect - 1) < 0.05 for r in ratios), (key, ratios)


def poisson_errors(neumann_order):
    """-u'' = (pi/2)^2 cos(pi x/2)，u = cos(pi x/2) + x，
    左 Neumann u'(0)=1，右 Dirichlet u(1)=1。"""
    errs = []
    for n in (33, 65, 129, 257):
        x = jnp.linspace(0.0, 1.0, n)
        h = 1.0 / (n - 1)
        # 齐次 bc 探矩阵：vmap 探 e_i 得到第 i 列，堆叠后转置。
        A = jax.vmap(lambda e: -second_derivative(
            e, h, bc_left=("neumann", 0.0), bc_right=("dirichlet", 0.0),
            neumann_order=neumann_order))(jnp.eye(n)).T
        A = A.at[-1].set(jnp.eye(n)[-1])  # Dirichlet 节点：方程换成 u=1
        rhs = (jnp.pi / 2) ** 2 * jnp.cos(jnp.pi * x / 2)
        # 非齐次 Neumann 的 ghost 常数项移到右端：
        # 二阶填充行0 多出 +2d/h，一阶填充多出 +d/h（d=1）。
        rhs = rhs.at[0].add(-(2.0 / h if neumann_order == 2 else 1.0 / h))
        rhs = rhs.at[-1].set(1.0)
        u = jnp.linalg.solve(A, rhs)
        errs.append(float(jnp.max(jnp.abs(u - (jnp.cos(jnp.pi * x / 2) + x)))))
    return errs


def test_poisson_neumann_fill_order_decides_global_order():
    e1 = poisson_errors(1)
    e2 = poisson_errors(2)
    ratios1 = [e1[i] / e1[i + 1] for i in range(3)]
    ratios2 = [e2[i] / e2[i + 1] for i in range(3)]
    assert all(abs(r / 2 - 1) < 0.05 for r in ratios1), ratios1  # 全局 O(h)
    assert all(abs(r / 4 - 1) < 0.05 for r in ratios2), ratios2  # 全局 O(h^2)
    # N=129 时差两个多量级（实测约 770 倍）
    assert e1[2] / e2[2] > 100


def test_neumann_boundary_laplacian_first_order_fill_halves():
    """f = cos(pi x)，f''(0) = -pi^2。一阶填充的边界 Laplacian
    收敛到 -pi^2/2（误差不消失）；二阶填充误差 O(h^2)。"""
    for n in (129, 257):
        x = jnp.linspace(0.0, 1.0, n)
        h = 1.0 / (n - 1)
        f = jnp.cos(jnp.pi * x)
        d1 = second_derivative(f, h, bc_left=("neumann", 0.0),
                               bc_right=("neumann", 0.0), neumann_order=1)
        assert abs(float(d1[0]) + np.pi ** 2 / 2) < 0.01
    errs = []
    for n in NS:
        x = jnp.linspace(0.0, 1.0, n)
        h = 1.0 / (n - 1)
        d2 = second_derivative(jnp.cos(jnp.pi * x), h,
                               bc_left=("neumann", 0.0),
                               bc_right=("neumann", 0.0), neumann_order=2)
        errs.append(abs(float(d2[0]) + np.pi ** 2))
    ratios = [errs[i] / errs[i + 1] for i in range(len(NS) - 1)]
    assert all(abs(r / 4 - 1) < 0.05 for r in ratios), ratios


def test_dirichlet_ghost_laplacian_is_identically_zero():
    """坑的实测：Dirichlet 节点上 ghost Laplacian 恒为零，
    不是物理的二阶导数（e^x 在 x=0 处真值是 1）。"""
    x = jnp.linspace(0.0, 1.0, 65)
    h = 1.0 / 64
    d = second_derivative(jnp.exp(x), h, bc_left=("dirichlet", 1.0),
                          bc_right=("dirichlet", float(jnp.e)))
    assert abs(float(d[0])) < 1e-12
    assert abs(float(d[-1])) < 1e-9
    # 不传 bc 走单边闭合，边界值就恢复正常
    d_free = second_derivative(jnp.exp(x), h)
    assert abs(float(d_free[0]) - 1.0) < 1e-3


def test_heat_equation_insulated_decay_and_conservation():
    """u_t = kappa u_xx，双端绝缘，u0 = cos(pi x)：
    振幅按 exp(-kappa pi^2 t) 衰减，总热量守恒。"""
    kappa, n = 0.1, 33
    x = jnp.linspace(0.0, 1.0, n)
    h = 1.0 / (n - 1)
    u0 = jnp.cos(jnp.pi * x)

    def rhs(t, u):
        return kappa * second_derivative(
            u, h, bc_left=("neumann", 0.0), bc_right=("neumann", 0.0))

    _, u = integrate(rhs, u0, dt=0.001, n_steps=500)  # t = 0.5
    exact = jnp.exp(-kappa * jnp.pi ** 2 * 0.5) * u0
    assert float(jnp.max(jnp.abs(u - exact))) < 2e-3
    assert abs(float(jnp.sum(u) - jnp.sum(u0))) < 1e-10


def test_fill_ghost_axis_and_face_varying_bc():
    """二维场沿 axis=1 填充，Dirichlet 值沿另一轴变化（广播）。"""
    f = jnp.arange(12.0).reshape(3, 4)
    g = jnp.array([10.0, 20.0, 30.0])  # 左边界值随行变化
    padded = fill_ghost(f, 0.5, ("dirichlet", g), ("neumann", 0.0), axis=1)
    assert padded.shape == (3, 6)
    # 左 ghost = 2g - f[:, 1]
    assert jnp.allclose(padded[:, 0], 2 * g - f[:, 1])
    # 右 Neumann 0：偶反射 ghost = f[:, -2]
    assert jnp.allclose(padded[:, -1], f[:, -2])
    # 原数组原样保留在中间
    assert jnp.allclose(padded[:, 1:-1], f)


def test_fill_ghost_periodic_width2_and_enforce():
    f = jnp.array([1.0, 2.0, 3.0, 4.0])
    padded = fill_ghost(f, 0.25, ("periodic",), ("periodic",), width=2)
    assert jnp.allclose(padded, jnp.array([3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0]))
    u = enforce_dirichlet(f, ("dirichlet", 9.0), ("neumann", 0.0))
    assert jnp.allclose(u, jnp.array([9.0, 2.0, 3.0, 4.0]))
