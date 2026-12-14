"""谱算子验证：解析函数求导，数值结果对解析导数。

测试函数取 f = sin(x) cos(2y) sin(3z)，盒子 [0, 2pi)^3，
导数都有闭式。谱精度下误差应接近 float64 机器精度 (~1e-14)。
另外测两个恒等式：div(curl v) = 0 和 curl(grad f) = 0，
这两个以后在 MHD 里对应 div B = 0 的保持，值得从第一天就盯着。
"""
import jax.numpy as jnp
import numpy as np

from pde.grid import PeriodicBox
from pde.operators import curl, derivative, div, grad, laplacian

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
