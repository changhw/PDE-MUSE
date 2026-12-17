"""Ghost point 边界条件：Dirichlet / Neumann / 周期。

Day 4 的单边 stencil 是"不引入域外点、模板在边界处偏置"；
ghost point 是另一条路线：在域外虚构一层（或几层）点，
用边界条件把它们的值定下来，内点模板就可以原封不动地
滑到边界上。两种路线以后都会用到：单边闭合适合"任何场
直接求导"，ghost 适合"边界条件本身是物理的一部分"
（壁面无穿透、绝缘边界、给定壁面温度……）。

网格约定：节点中心（node-centered），边界节点就在边界上，
f[0] 是 x=0 处的值，ghost 点在 x=-h, -2h, ...。
（另一种约定是 cell-centered，边界落在 ghost 与首个内点
之间的面上，公式不同；我们 R-Z 网格选了节点中心，
全程保持一致。）

填充公式（左边界，k = 1..width，g 是给定值）：
- Dirichlet f(0) = g：奇反射 f_{-k} = 2g - f_k。
  ghost 值误差 O(h^2)（对 f = x^2 恰好差 2h^2，测试里测）。
- Neumann f'(0) = d，二阶填充：偶反射 f_{-k} = f_k - 2k h d，
  等价于要求中心差分 (f_1 - f_{-1})/(2h) = d 精确成立，
  ghost 值误差 O(h^3)。
- Neumann 一阶填充：f_{-k} = f_0 - k h d，
  等价于单边差分 (f_0 - f_{-1})/h = d，ghost 值误差 O(h^2)。
- 周期：直接 wrap 对侧的值，精确无误差。

为什么填充阶数值得单独讲——今天的核心教学点：
ghost 值误差会被导数模板除以 h（一阶导数）或 h^2（二阶导数）。
拿二阶 Laplacian 在 Neumann 边界点上用：
一阶填充的 ghost 误差 O(h^2) 除以 h^2，边界点截断误差 O(1)，
不随加密消失（f = cos(pi x) 时边界 Laplacian 收敛到真值的一半）；
二阶填充的 ghost 误差 O(h^3) 除以 h^2，截断误差 O(h)，
再经椭圆型方程的整体平滑，全局解恢复 O(h^2)。
所以"边界条件差一阶"不是小事：它能把整个解的阶数拉低一阶。
测试里用 1D Poisson 把这件事测成数字（一阶填充全局 O(h)、
二阶填充 O(h^2)，N=129 时误差差两个量级）。

Dirichlet 的一个坑：节点在边界上时 f_0 = g 本来就是已知的，
PDE 方程根本不在这个节点上列。奇反射 ghost 代入 Laplacian
得到 (2g - f_1 - 2g + f_1)/h^2 = 0——恒为零，
因为奇反射是反对称延拓，反对称中心的二阶导数必然为零。
所以 Dirichlet ghost 不是用来算边界 Laplacian 的；
它的用途是给伸出边界的模板供点（如四阶一阶导数在 i=1 处），
或者 cell-centered 网格。想在 Dirichlet 边界点上要一个
有意义的二阶导数值，用 Day 4 路线的单边闭合
（second_derivative 在没给 bc 时就是这么做的）。

JAX 写法要点：
- 填充就是拼接：jnp.concatenate([ghost_left, f, ghost_right])，
  没有原地赋值。bc 的 value/deriv 可以是标量，也可以是
  与边界"面"同形的数组（沿其它轴变化的边界条件，
  如壁面温度沿 Z 分布），靠广播对齐。
- bc 的类型字符串和 neumann_order 是 Python 层面的选择，
  jit 时走哪条分支在追踪期就定死了，运行期零开销；
  真正进 XLA 程序的只有数值运算。
"""
import jax.numpy as jnp


def _ghost_side(g, h, bc, side, width, neumann_order):
    """一侧的 ghost 层，形状 (width, *face_shape)，按坐标升序排列。

    g 已把目标轴挪到第 0 轴；side 是 "left" 或 "right"。
    返回顺序与拼接后的坐标顺序一致：左侧从最外层 ghost 到
    紧邻边界的 ghost，右侧反之。
    """
    kind = bc[0]
    if kind == "periodic":
        if side == "left":
            return g[-width:]
        return g[:width]
    if kind == "dirichlet":
        value = bc[1]
        # f_{-k} = 2g - f_k（k=1..width）；右侧镜像 f_{n-1+k} = 2g - f_{n-1-k}
        if side == "left":
            inner = g[1:width + 1][::-1]      # f_width ... f_1
        else:
            inner = g[-width - 1:-1][::-1]    # f_{n-2} ... f_{n-1-width}
        return 2 * value - inner
    if kind == "neumann":
        deriv = bc[1]  # 沿 +axis 方向的导数 df/dx，左右边界同义
        ks = jnp.arange(1, width + 1, dtype=g.dtype)
        # 广播形状：(width, 1, 1, ...) 对齐 face 的各轴
        kshape = (width,) + (1,) * (g.ndim - 1)
        ks = ks.reshape(kshape)
        if neumann_order == 2:
            # f_{-k} = f_k - 2kh d；右侧 f_{n-1+k} = f_{n-1-k} + 2kh d
            if side == "left":
                inner = g[1:width + 1][::-1]
                return inner - 2 * ks[::-1] * h * deriv
            inner = g[-width - 1:-1][::-1]
            return inner + 2 * ks * h * deriv
        if neumann_order == 1:
            # f_{-k} = f_0 - kh d；右侧 f_{n-1+k} = f_{n-1} + kh d
            if side == "left":
                return g[0] - ks[::-1] * h * deriv
            return g[-1] + ks * h * deriv
        raise ValueError(f"neumann_order 只能是 1 或 2，收到 {neumann_order}")
    raise ValueError(f"未知边界条件类型 {kind!r}，应为 dirichlet/neumann/periodic")


def fill_ghost(f, h, bc_left, bc_right, axis=0, width=1, neumann_order=2):
    """在 axis 两端各拼 width 层 ghost 点，返回加宽后的数组。

    bc_left / bc_right 形如 ("dirichlet", value)、
    ("neumann", deriv) 或 ("periodic",)。deriv 是沿 +axis
    方向的导数（不是外法向导数！左边界外法向是 -x，
    若物理上给的是外法向通量，传入前自己变号）。
    value / deriv 可为标量或与边界面同形的数组。
    neumann_order=1 只用于对照实验，正式计算用默认的 2。
    """
    if width < 1:
        raise ValueError(f"width 至少为 1，收到 {width}")
    g = jnp.moveaxis(f, axis, 0)
    if g.shape[0] < width + 1:
        raise ValueError(f"axis 方向只有 {g.shape[0]} 个点，width={width} 不够反射")
    left = _ghost_side(g, h, bc_left, "left", width, neumann_order)
    right = _ghost_side(g, h, bc_right, "right", width, neumann_order)
    padded = jnp.concatenate([left, g, right], axis=0)
    return jnp.moveaxis(padded, 0, axis)


def enforce_dirichlet(f, bc_left, bc_right, axis=0):
    """把 Dirichlet 边界节点的值强制设为给定值，其余 bc 不动。

    时间推进里每步 RHS 算完后调用：边界节点不参与演化，
    值恒为给定（可以随时间变，调用时传入当下值即可）。
    """
    g = jnp.moveaxis(f, axis, 0)
    if bc_left[0] == "dirichlet":
        g = g.at[0].set(bc_left[1])
    if bc_right[0] == "dirichlet":
        g = g.at[-1].set(bc_right[1])
    return jnp.moveaxis(g, 0, axis)
