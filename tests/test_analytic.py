"""解析输入层验证：自动微分导数对两条独立的参照。

1. SymPy 符号求导再 lambdify（与 AD 完全不同的代码路径）；
2. Day 1 的谱微分算子（周期函数时，FFT 求导对 AD 求导）。
两条都对到机器精度，才说明 lambdify 翻译和 grad/vmap 拼装没错。
另外测参数覆盖/参数敏感性、向量场 div/curl、div(curl A)=0、
字符串公式、未声明符号报错、jit 兼容，以及一个 tokamak 味儿的
例子：椭圆截面 psi(R, Z) 在磁轴处梯度为零。
"""
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import sympy

from pde.analytic import AnalyticField, AnalyticVectorField
from pde.grid import PeriodicBox
from pde.operators import grad as spectral_grad
from pde.operators import laplacian as spectral_laplacian

x, y, z, a, k = sympy.symbols("x y z a k")
# 故意选带 exp/sqrt/参数的非平凡公式，避免只测 sin/cos 的舒适区。
EXPR = a * sympy.sin(x) * sympy.exp(-(y**2) / 2) + sympy.sqrt(z**2 + k)
FIELD = AnalyticField(EXPR, [x, y, z], parameters={a: 1.3, k: 0.7})

rng = np.random.default_rng(0)
PTS = [jnp.asarray(rng.uniform(-1.5, 1.5, size=(9, 8, 7)))
       for _ in range(3)]


def max_err(u, v):
    return float(jnp.max(jnp.abs(u - v)))


def symbolic(expr, *coords, a_val=1.3, k_val=0.7):
    """参照路径：符号表达式直接 lambdify 求值。"""
    func = sympy.lambdify((x, y, z, a, k), expr, modules="jax")
    return func(*coords, a_val, k_val)


def test_value_matches_symbolic():
    assert max_err(FIELD(*PTS), symbolic(EXPR, *PTS)) < 1e-14


def test_gradient_matches_symbolic_derivative():
    exact = jnp.stack([symbolic(sympy.diff(EXPR, v), *PTS)
                       for v in (x, y, z)])
    assert max_err(FIELD.gradient(*PTS), exact) < 1e-13
    for axis in range(3):
        assert max_err(FIELD.partial(axis, *PTS), exact[axis]) < 1e-13


def test_laplacian_and_hessian_match_symbolic():
    lap_exact = symbolic(sum(sympy.diff(EXPR, v, 2) for v in (x, y, z)),
                         *PTS)
    assert max_err(FIELD.laplacian(*PTS), lap_exact) < 1e-12
    hess = FIELD.hessian(*PTS)
    assert hess.shape == (3, 3) + PTS[0].shape
    for i, vi in enumerate((x, y, z)):
        for j, vj in enumerate((x, y, z)):
            exact = symbolic(sympy.diff(EXPR, vi, vj), *PTS)
            assert max_err(hess[i, j], exact) < 1e-12


def test_parameter_override_and_sensitivity():
    # 覆盖参数 a 后应与符号路径在新参数下一致。
    assert max_err(FIELD(*PTS, a=2.0),
                   symbolic(EXPR, *PTS, a_val=2.0)) < 1e-14
    # df/da 的 AD 结果对符号导数。
    exact = symbolic(sympy.diff(EXPR, a), *PTS)
    assert max_err(FIELD.parameter_gradient("a", *PTS), exact) < 1e-13
    with pytest.raises(TypeError):
        FIELD(*PTS, unknown=1.0)


def test_gradient_matches_spectral_operator():
    """周期函数：AD 梯度 vs Day 1 谱梯度，两条独立路径互校。"""
    box = PeriodicBox(shape=(24, 24, 24), lengths=(2 * np.pi,) * 3)
    X, Y, Z = box.meshgrid()
    f = AnalyticField(sympy.sin(x) * sympy.cos(2 * y) * sympy.sin(3 * z),
                      [x, y, z])
    values = f(X, Y, Z)
    assert max_err(f.gradient(X, Y, Z),
                   spectral_grad(values, box)) < 1e-12
    assert max_err(f.laplacian(X, Y, Z),
                   spectral_laplacian(values, box)) < 1e-11


def test_vector_field_div_curl_and_div_curl_zero():
    # A 任意取，B = curl A 符号求出后建成向量场，div B 必须为零
    # （这正是以后用矢势构造无散 B 的做法）。
    A = [sympy.sin(y) * sympy.cos(z),
         sympy.exp(x / 3) * sympy.sin(z),
         sympy.cos(x) * sympy.sin(2 * y)]
    curl_a = [sympy.diff(A[2], y) - sympy.diff(A[1], z),
              sympy.diff(A[0], z) - sympy.diff(A[2], x),
              sympy.diff(A[1], x) - sympy.diff(A[0], y)]
    B = AnalyticVectorField(curl_a, [x, y, z])
    assert float(jnp.max(jnp.abs(B.divergence(*PTS)))) < 1e-13
    # B 本身的 curl 对符号结果。
    curl_b_exact = []
    for i, (j, l) in enumerate([(1, 2), (2, 0), (0, 1)]):
        vj, vl = (x, y, z)[j], (x, y, z)[l]
        expr = sympy.diff(curl_a[l], vj) - sympy.diff(curl_a[j], vl)
        func = sympy.lambdify((x, y, z), expr, modules="jax")
        curl_b_exact.append(func(*PTS))
    assert max_err(B.curl(*PTS), jnp.stack(curl_b_exact)) < 1e-12


def test_string_input_and_unknown_symbol():
    f = AnalyticField("a*sin(x) + y**2", [x, y], parameters={a: 2.0})
    exact = 2.0 * jnp.sin(PTS[0]) + PTS[1] ** 2
    assert max_err(f(PTS[0], PTS[1]), exact) < 1e-14
    with pytest.raises(ValueError):
        AnalyticField(sympy.sin(x) + z, [x, y])   # z 未声明


def test_jit_compatible():
    # 解析场要能进 jit 的 RHS：值和拉普拉斯一起编译，结果不变。
    jitted = jax.jit(lambda X, Y, Z: FIELD(X, Y, Z)
                     + FIELD.laplacian(X, Y, Z))
    plain = FIELD(*PTS) + FIELD.laplacian(*PTS)
    assert max_err(jitted(*PTS), plain) < 1e-13


def test_tokamak_like_psi_axis():
    """椭圆截面磁通 psi(R, Z)：磁轴处 grad psi = 0，轴外指向外。"""
    R, Z, R0, kappa, psi0 = sympy.symbols("R Z R0 kappa psi0")
    psi = AnalyticField(
        psi0 * (((R - R0) / 0.5) ** 2 + (Z / (0.5 * kappa)) ** 2),
        [R, Z], parameters={R0: 1.7, kappa: 1.6, psi0: 0.3})
    grad_axis = psi.gradient(jnp.asarray(1.7), jnp.asarray(0.0))
    assert float(jnp.max(jnp.abs(grad_axis))) < 1e-14
    # 外侧中平面上 dpsi/dR > 0（psi 向外增大），且与手算值一致：
    # d/dR [0.3*((R-1.7)/0.5)^2] 在 R=2.0 处 = 0.3*2*0.3/0.25 = 0.72
    dpsi_dR = psi.partial(0, jnp.asarray(2.0), jnp.asarray(0.0))
    assert abs(float(dpsi_dR) - 0.72) < 1e-14
