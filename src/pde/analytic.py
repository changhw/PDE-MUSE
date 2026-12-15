"""解析公式输入层：SymPy 表达式 -> JAX 函数，导数走自动微分。

为什么需要这一层：MHD 里大量输入是解析公式——初值扰动、Solov'ev
平衡的 psi(R, Z)、边界上的源项……手写成 jnp 代码再手推导数，既容易
抄错，改公式时还要重推。这里让用户只写一遍 SymPy 公式：

    x, y, z, a = sympy.symbols("x y z a")
    f = AnalyticField(a * sympy.sin(x) * sympy.cos(2*y), [x, y, z],
                      parameters={a: 1.0})
    f(X, Y, Z)            # 在网格上求值
    f.gradient(X, Y, Z)   # grad f，自动微分，不用手推
    f.laplacian(X, Y, Z)
    f(X, Y, Z, a=2.0)     # 参数可在调用时覆盖默认值

导数为什么走自动微分 (AD) 而不是让 SymPy 符号求导再 lambdify：
两者数学上等价（测试里互相校验），但 AD 不产生符号膨胀——公式越
复杂，符号导数越长；AD 只是对同一段数值代码做链式法则，成本与
求值同量级。而且以后做参数敏感性/伴随梯度时，本来就要对整条
计算链求导，解析输入从第一天就是可微的，省得返工。

实现要点（JAX 写法）：
- sympy.lambdify(..., modules="jax") 把表达式翻译成只用 jnp 运算
  的 Python 函数，所以它天然可 jit、可 grad、可 vmap。
- jax.grad 只对"标量输入 -> 标量输出"的函数求导，所以内部先把
  公式看成单点函数 f(point)，point 是长度 ndim 的向量；网格上的
  导数 = 把坐标数组拍平后 vmap(grad) 再 reshape 回来。vmap 在这里
  不是 Python 循环，而是告诉 XLA"同一段计算对每个点独立做"，
  jit 后是一个融合的 kernel。
- 参数也作为普通标量参数传进 lambdified 函数，因此对参数求导
  （敏感性）与对坐标求导是同一套机制，见 parameter_gradient。
"""
import jax
import jax.numpy as jnp
import sympy


def _parse(expr, symbols):
    """把字符串公式解析成 SymPy 表达式；已是表达式则原样返回。

    字符串解析时把已声明的变量/参数放进 locals，这样 "a*sin(x)"
    里的 x、a 会绑定到用户声明的符号（带假设等），而不是新建同名
    符号。注意 sympify 会执行 Python 求值，只接受可信输入——这里
    公式来自我们自己的代码，不是外部用户输入。
    """
    if isinstance(expr, str):
        locals_ = {s.name: s for s in symbols}
        return sympy.sympify(expr, locals=locals_)
    return sympy.sympify(expr)


class AnalyticField:
    """一个标量解析场 f(variables; parameters)。

    variables: 坐标符号列表，顺序即调用时传坐标的顺序，如 [x, y, z]
    或柱坐标的 [R, Z, phi]（本层不关心坐标系的几何意义，度规是
    以后几何层的事；这里的 gradient 是对所给变量的普通偏导）。
    parameters: {符号: 默认值}，调用时可用关键字覆盖，如 f(..., a=2)。
    """

    def __init__(self, expr, variables, parameters=None):
        self.variables = list(variables)
        self.parameters = dict(parameters or {})
        expr = _parse(expr, self.variables + list(self.parameters))
        unknown = expr.free_symbols - set(self.variables) - set(self.parameters)
        if unknown:
            names = ", ".join(sorted(s.name for s in unknown))
            raise ValueError(
                f"表达式里有未声明的符号: {names}；"
                "请把它们放进 variables 或 parameters")
        self.expr = expr
        # lambdify 的参数顺序固定为 (坐标..., 参数...)，后面所有
        # 求值/求导都按这个顺序拼参数，避免顺序不一致的隐蔽 bug。
        self._param_symbols = list(self.parameters)
        self._func = sympy.lambdify(
            self.variables + self._param_symbols, expr, modules="jax")

    # ---- 内部工具 -------------------------------------------------
    def _param_values(self, overrides):
        unknown = set(overrides) - {s.name for s in self._param_symbols}
        if unknown:
            raise TypeError(f"未声明的参数: {', '.join(sorted(unknown))}")
        return tuple(
            overrides.get(s.name, self.parameters[s])
            for s in self._param_symbols)

    def _broadcast(self, coords):
        if len(coords) != len(self.variables):
            raise ValueError(
                f"需要 {len(self.variables)} 个坐标，收到 {len(coords)} 个")
        return jnp.broadcast_arrays(
            *[jnp.asarray(c, dtype=jnp.float64) for c in coords])

    def _point_func(self, param_values):
        """单点函数 point -> f(point)，供 grad/jacfwd 使用。"""
        func = self._func
        return lambda point: func(*point, *param_values)

    def _map_over_grid(self, point_fn, coords):
        """把单点函数 point_fn 用 vmap 作用到整个坐标网格上。

        coords 是广播后的坐标数组（同 shape）；拍平、堆成 (N, ndim)
        的点阵、vmap、再 reshape 回网格 shape。point_fn 输出标量时
        结果 shape = 网格 shape；输出向量 (ndim,) 时结果在最前面多
        一维分量轴，与 operators.grad 的约定一致。
        """
        shape = coords[0].shape
        points = jnp.stack([c.reshape(-1) for c in coords], axis=1)
        out = jax.vmap(point_fn)(points)
        if out.ndim == 1:            # 每点一个标量
            return out.reshape(shape)
        return out.reshape(shape + out.shape[1:]).transpose(
            (len(shape),) + tuple(range(len(shape))))

    # ---- 求值与导数 -----------------------------------------------
    def __call__(self, *coords, **param_overrides):
        """在坐标数组上求值（坐标可广播，如 meshgrid 的 X, Y, Z）。"""
        coords = self._broadcast(coords)
        values = self._func(*coords, *self._param_values(param_overrides))
        # 常量表达式 lambdify 后返回标量，广播回网格 shape。
        return jnp.broadcast_to(jnp.asarray(values, dtype=jnp.float64),
                                coords[0].shape)

    def partial(self, axis, *coords, **param_overrides):
        """对第 axis 个变量的偏导，自动微分求得。"""
        coords = self._broadcast(coords)
        point_fn = self._point_func(self._param_values(param_overrides))
        # grad 对向量输入返回同 shape 的梯度向量，取第 axis 个分量。
        return self._map_over_grid(
            lambda p: jax.grad(point_fn)(p)[axis], coords)

    def gradient(self, *coords, **param_overrides):
        """梯度，结果 shape (ndim, *grid_shape)，分量轴在最前。"""
        coords = self._broadcast(coords)
        point_fn = self._point_func(self._param_values(param_overrides))
        return self._map_over_grid(jax.grad(point_fn), coords)

    def hessian(self, *coords, **param_overrides):
        """Hessian 矩阵，结果 shape (ndim, ndim, *grid_shape)。"""
        coords = self._broadcast(coords)
        point_fn = self._point_func(self._param_values(param_overrides))
        # jacfwd(grad(f))：先 grad 得到向量函数，再对它求 Jacobian。
        # 前向模式适合"输入维数小（2-3）、输出是矩阵"的情形。
        hess = jax.jacfwd(jax.grad(point_fn))
        points = jnp.stack([c.reshape(-1) for c in coords], axis=1)
        out = jax.vmap(hess)(points)              # (N, ndim, ndim)
        shape = coords[0].shape
        return out.reshape(shape + out.shape[1:]).transpose(
            (len(shape), len(shape) + 1) + tuple(range(len(shape))))

    def laplacian(self, *coords, **param_overrides):
        """拉普拉斯 = Hessian 的迹。"""
        hess = self.hessian(*coords, **param_overrides)
        return sum(hess[i, i] for i in range(len(self.variables)))

    def parameter_gradient(self, name, *coords, **param_overrides):
        """对某个参数的偏导 df/dparam（参数敏感性的最基本形态）。

        坐标固定、只让这一个参数成为被求导的标量输入：grad 的
        argnums 机制在这里手动实现为"把参数包成单变量函数"。
        """
        if name not in {s.name for s in self._param_symbols}:
            raise TypeError(f"未声明的参数: {name}")
        coords = self._broadcast(coords)
        values = list(self._param_values(param_overrides))
        idx = [s.name for s in self._param_symbols].index(name)

        def at_point(point, param):
            vals = values[:idx] + [param] + values[idx + 1:]
            return self._func(*point, *vals)

        return self._map_over_grid(
            lambda p: jax.grad(lambda q: at_point(p, q))(values[idx]),
            coords)


class AnalyticVectorField:
    """向量解析场，components 是与 variables 等长的表达式列表。

    以后 MHD 的 B(R, Z, phi) 初值/平衡场就是这个形态。div/curl 走
    Jacobian 的自动微分：jacfwd 对单点向量函数求 (ndim, ndim)
    Jacobian J[i, j] = dF_i/dx_j，div = trace(J)，curl 取反对称部分。
    注意这里仍是笛卡尔式的普通偏导；柱/环坐标下带度规的 div/curl
    是几何层的事，不要混用。
    """

    def __init__(self, components, variables, parameters=None):
        if len(components) != len(variables):
            raise ValueError("components 个数须与 variables 相同")
        self.fields = [AnalyticField(c, variables, parameters)
                       for c in components]
        self.variables = self.fields[0].variables

    def __call__(self, *coords, **param_overrides):
        """求值，结果 shape (ndim, *grid_shape)。"""
        return jnp.stack([f(*coords, **param_overrides)
                          for f in self.fields])

    def jacobian(self, *coords, **param_overrides):
        """Jacobian，结果 shape (ndim, ndim, *grid_shape)。"""
        rows = [f.gradient(*coords, **param_overrides) for f in self.fields]
        return jnp.stack(rows)

    def divergence(self, *coords, **param_overrides):
        jac = self.jacobian(*coords, **param_overrides)
        return sum(jac[i, i] for i in range(len(self.variables)))

    def curl(self, *coords, **param_overrides):
        if len(self.variables) != 3:
            raise ValueError("curl 只对三维场定义")
        jac = self.jacobian(*coords, **param_overrides)
        return jnp.stack([
            jac[2, 1] - jac[1, 2],
            jac[0, 2] - jac[2, 0],
            jac[1, 0] - jac[0, 1],
        ])
