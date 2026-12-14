"""谱算子验证：解析函数求导，数值结果对解析导数。

测试函数取 f = sin(x) cos(2y) sin(3z)，盒子 [0, 2pi)^3，
导数都有闭式。谱精度下误差应接近 float64 机器精度 (~1e-14)。
另外测两个恒等式：div(curl v) = 0 和 curl(grad f) = 0，
这两个以后在 MHD 里对应 div B = 0 的保持，值得从第一天就盯着。
"""
import jax
import jax.numpy as jnp
import numpy as np

from pde.grid import PeriodicBox
from pde.operators import _k_mesh, curl, derivative, div, grad, laplacian

GRID = PeriodicBox(shape=(32, 32, 32), lengths=(2 * np.pi,) * 3)
X, Y, Z = GRID.meshgrid()
F = jnp.sin(X) * jnp.cos(2 * Y) * jnp.sin(3 * Z)


def max_err(a, b):
    return float(jnp.max(jnp.abs(a - b)))


def test_derivative_x():
    exact = jnp.cos(X) * jnp.cos(2 * Y) * jnp.sin(3 * Z)
    assert max_err(derivative(F, GRID, axis=0), exact) < 1e-12


def test_grad():
    exact = jnp.stack([
        jnp.cos(X) * jnp.cos(2 * Y) * jnp.sin(3 * Z),
        -2 * jnp.sin(X) * jnp.sin(2 * Y) * jnp.sin(3 * Z),
        3 * jnp.sin(X) * jnp.cos(2 * Y) * jnp.cos(3 * Z),
    ])
    assert max_err(grad(F, GRID), exact) < 1e-12


def test_laplacian():
    # -(1^2 + 2^2 + 3^2) f = -14 f
    assert max_err(laplacian(F, GRID), -14 * F) < 1e-11


def test_div_curl_zero():
    v = jnp.stack([F, jnp.cos(X) * jnp.sin(Y), jnp.sin(2 * Z) * jnp.cos(Y)])
    assert max_err(div(curl(v, GRID), GRID), 0.0) < 1e-11


def test_curl_grad_zero():
    assert max_err(curl(grad(F, GRID), GRID), 0.0) < 1e-11


def test_sparse_k_mesh():
    grid = PeriodicBox(shape=(7, 8, 9), lengths=(2 * np.pi, 3 * np.pi, 4 * np.pi))
    sparse = _k_mesh(grid)
    dense = jnp.meshgrid(*grid.wavenumbers(), indexing="ij")
    assert tuple(k.shape for k in sparse) == ((7, 1, 1), (1, 8, 1), (1, 1, 9))
    for k, expected in zip(sparse, dense):
        np.testing.assert_array_equal(jnp.broadcast_to(k, grid.shape), expected)


def test_operators_rectangular_grid():
    grid = PeriodicBox(shape=(7, 8, 9), lengths=(2 * np.pi, 3 * np.pi, 4 * np.pi))
    x, y, z = grid.meshgrid()
    a, b, c = (2 * np.pi * m / L for m, L in zip((1, 2, 3), grid.lengths))
    f = jnp.sin(a * x) * jnp.cos(b * y) * jnp.sin(c * z)
    fx = a * jnp.cos(a * x) * jnp.cos(b * y) * jnp.sin(c * z)
    fy = -b * jnp.sin(a * x) * jnp.sin(b * y) * jnp.sin(c * z)
    fz = c * jnp.sin(a * x) * jnp.cos(b * y) * jnp.cos(c * z)
    v = jnp.stack([f, 2 * f, -f])
    expected = (
        jnp.stack([fx, fy, fz]),
        jnp.stack([fx, fy, fz]),
        fx + 2 * fy - fz,
        jnp.stack([-fy - 2 * fz, fz + fx, 2 * fx - fy]),
        -(a**2 + b**2 + c**2) * f,
    )

    def evaluate(f, v):
        return (
            jnp.stack([derivative(f, grid, axis=i) for i in range(3)]),
            grad(f, grid),
            div(v, grid),
            curl(v, grid),
            laplacian(f, grid),
        )

    for run in (evaluate, jax.jit(evaluate)):
        for actual, exact in zip(run(f, v), expected):
            assert actual.shape == exact.shape
            np.testing.assert_allclose(actual, exact, rtol=0, atol=1e-11)
