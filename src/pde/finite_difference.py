"""非周期方向的有限差分导数：一阶（Day 4）与二阶（Day 5）。

为什么需要它：谱方法（Day 1）只适用于周期方向。tokamak 的 R、Z 方向
有真实边界（等离子体边缘、壁），那里的导数只能用边界内侧的点拼，
这就是单边 stencil（one-sided stencil）。ghost point + Dirichlet/
Neumann 是另一条路线（boundary.py，Day 5）：域外虚构点层，
用边界条件定值，内点模板原样滑到边界。两条路线分工：
单边闭合不需要边界条件数据、任何场直接求导；
ghost 把物理边界条件显式带进格式（Neumann 边界的 Laplacian
就靠它）。二阶导数两种都支持，见 second_derivative。

格式（均匀网格，间距 h）：
- 内点中心差分：二阶 (-1, 0, 1)/2h，
  四阶 (1, -8, 0, 8, -1)/12h（作用在 i-2..i+2 上，系数依次为
  f_{i-2} 的 +1、f_{i-1} 的 -8、f_{i+1} 的 +8、f_{i+2} 的 -1）。
- 四阶内点在 i=1 和 i=n-2 处模板伸出边界，改用四阶偏置模板
  （i=1 处用 f_0..f_4，系数 (-3, -10, 18, -6, 1)/12h，右端镜像）。
- 边界点单边模板，可选阶数 boundary_order：
    二阶 (-3, 4, -1)/2h
    三阶 (-11, 18, -9, 2)/6h
    四阶 (-25, 48, -36, 16, -3)/12h
  右边界是左边界的镜像（系数反序并变号）。

边界阶数怎么选——这是今天的教学点。直觉上边界也该用四阶，
但工程上常用三阶闭合配四阶内点，理由有三：
1. Gustafsson 的结果：对双曲型初边值问题，边界闭合比内点低一阶，
   解的全局精度通常仍保持内点阶数。注意这说的是 PDE 解的误差，
   不是边界点上导数本身的逐点误差——后者实打实是 O(h^3)，
   测试里能直接测到。所以"低一阶够用"依赖误差的传播与衰减，
   不是模板本身变准了。
2. 模板越宽、系数越大，越放大噪声与舍入：四阶单边系数绝对值之和
   是 128/12h ≈ 10.7/h，三阶是 40/6h ≈ 6.7/h，二阶是 8/2h = 4/h。
   场里有小扰动叠在大背景上时（MHD 的常态），这个放大因子直接
   决定导数的噪声底。
3. 稳定性：单边闭合会给半离散算子带来非正规性甚至正实部特征值，
   阶数越高越容易在长时间推进中激发边界模。严格的能量稳定处理
   是 SBP-SAT（summation-by-parts + 弱边界条件），以后讨论
   div(B) 清理时会回来。
所以默认 boundary_order = 内点阶数 - 1（四阶内点配三阶闭合），
但参数开放，测试里二/三/四阶做收敛对照，数字自己说话。

JAX 写法要点：
- 数组不可变，没有 out[0] = ... 这种原地赋值；用 .at[].set()
  做函数式更新，它返回新数组，jit 能把它融进同一个 XLA 程序。
- 先 moveaxis 把求导方向挪到第 0 轴，写一份一维逻辑，
  其余轴靠切片广播自动向量化——不需要 vmap。vmap 适合"单点函数
  拍到网格上"（Day 3 的解析层），切片适合"模板滑过网格"。
- order / boundary_order 是普通 Python int，jit 时是编译期常量
  （用 functools.partial 或 static_argnums 固定），不同阶数
  编译出不同的程序，这正是我们想要的：模板在编译期展开，
  运行期零分支。
"""
import jax.numpy as jnp

# 左边界单边模板系数（已含分母，实际导数 = sum(c_i * f_i) / h）。
# 推导：要求模板对 1, x, x^2, ... 逐次精确，解 Vandermonde 系统，
# m 个点给出 m-1 阶精度。右边界系数 = 左系数反序变号（镜像对称）。
_ONE_SIDED = {
    2: (-3.0 / 2, 4.0 / 2, -1.0 / 2),
    3: (-11.0 / 6, 18.0 / 6, -9.0 / 6, 2.0 / 6),
    4: (-25.0 / 12, 48.0 / 12, -36.0 / 12, 16.0 / 12, -3.0 / 12),
}


def first_derivative(f, h, axis=0, order=4, boundary_order=None):
    """沿 axis 的一阶导数，均匀网格间距 h，非周期边界。

    order: 内点中心差分阶数，2 或 4。
    boundary_order: 边界单边模板阶数，2/3/4；
        默认内点阶数减一（四阶内点 -> 三阶闭合，见模块 docstring），
        二阶内点默认二阶闭合。
    f 形状任意，axis 方向至少需要 max(order, boundary_order) + 1 个点。
    """
    if order not in (2, 4):
        raise ValueError(f"order 只能是 2 或 4，收到 {order}")
    if boundary_order is None:
        boundary_order = 3 if order == 4 else 2
    if boundary_order not in _ONE_SIDED:
        raise ValueError(f"boundary_order 只能是 2/3/4，收到 {boundary_order}")

    g = jnp.moveaxis(f, axis, 0)
    n = g.shape[0]
    need = max(order, boundary_order) + 1
    if n < need:
        raise ValueError(f"axis 方向只有 {n} 个点，至少需要 {need} 个")

    out = jnp.empty_like(g)

    # 内点：中心差分。切片 g[2:] - g[:-2] 一次算完所有内点，
    # 其余轴自动广播——这就是"模板滑过网格"的向量化写法。
    if order == 2:
        out = out.at[1:-1].set((g[2:] - g[:-2]) / (2 * h))
    else:
        out = out.at[2:-2].set(
            (g[:-4] - 8 * g[1:-3] + 8 * g[3:-1] - g[4:]) / (12 * h))
        # i=1 / i=n-2：四阶偏置模板（5 点全在域内），右端镜像。
        out = out.at[1].set(
            (-3 * g[0] - 10 * g[1] + 18 * g[2] - 6 * g[3] + g[4]) / (12 * h))
        out = out.at[-2].set(
            (-g[-5] + 6 * g[-4] - 18 * g[-3] + 10 * g[-2] + 3 * g[-1])
            / (12 * h))

    # 边界点：单边模板。系数元组在编译期展开成几次乘加。
    coeffs = _ONE_SIDED[boundary_order]
    left = sum(c * g[i] for i, c in enumerate(coeffs))
    right = -sum(c * g[-1 - i] for i, c in enumerate(coeffs))
    out = out.at[0].set(left / h)
    out = out.at[-1].set(right / h)

    return jnp.moveaxis(out, 0, axis)


# 二阶导数单边/偏置闭合系数（实际导数 = sum(c_i f_i) / h^2）。
# 同样由 Vandermonde 精确性条件解出（有理数精确求解后抄入）：
# - 二阶闭合 4 点 (2, -5, 4, -1)，对三次多项式精确。
# - 四阶闭合在 i=0 用 6 点、i=1 用 6 点偏置模板，对五次多项式精确。
# 注意四阶闭合系数绝对值之和约 53/h^2，而内点模板只有 64/12h^2
# 约 5.3/h^2——边界点二阶导数的噪声放大是内点的十倍。
# 这是单边闭合的老问题（Day 4 讲过一阶导数版），阶数越高越甚；
# 真要高阶精度又怕噪声，ghost + 物理边界条件或 SBP-SAT 是出路。
_SECOND_ONE_SIDED_2 = (2.0, -5.0, 4.0, -1.0)
_SECOND_ONE_SIDED_4 = (15.0 / 4, -77.0 / 6, 107.0 / 6, -13.0, 61.0 / 12, -5.0 / 6)
_SECOND_BIASED_4 = (5.0 / 6, -5.0 / 4, -1.0 / 3, 7.0 / 6, -1.0 / 2, 1.0 / 12)


def second_derivative(f, h, axis=0, order=2, bc_left=None, bc_right=None,
                      neumann_order=2):
    """沿 axis 的二阶导数，均匀网格间距 h。

    order=2（默认）：内点 (f_{i-1} - 2f_i + f_{i+1})/h^2。
        给了 bc 的一侧用 ghost 填充（boundary.fill_ghost），
        同一模板算到边界点——Neumann 边界的 Laplacian 靠这个；
        没给 bc 的一侧用二阶单边闭合 (2, -5, 4, -1)/h^2。
        注意 Dirichlet 侧 ghost 代入得到恒为零（奇反射反对称，
        见 boundary.py 的说明）：Dirichlet 节点值已知、PDE 不在
        那里列方程，这个零不要当物理量用；想要边界点真实的
        二阶导数值，那一侧就别传 bc，走单边闭合。
    order=4：内点五点模板 (-1, 16, -30, 16, -1)/12h^2，
        i=1/n-2 偏置六点闭合，边界单边六点闭合，全程四阶。
        四阶不接受 Dirichlet/Neumann ghost：反射填充的 ghost
        误差 O(h^2)/O(h^3) 除以 h^2 后会把边界精度拉回
        O(1)/O(h)，名义四阶名不副实——要么单边闭合，
        要么以后做高阶 ghost 外推。周期 bc 两侧都给则 wrap，
        模板处处中心差分，精确无闭合误差。
    """
    from pde.boundary import fill_ghost

    if order not in (2, 4):
        raise ValueError(f"order 只能是 2 或 4，收到 {order}")
    g = jnp.moveaxis(f, axis, 0)
    n = g.shape[0]

    if order == 4:
        periodic = (bc_left is not None and bc_right is not None
                    and bc_left[0] == "periodic" and bc_right[0] == "periodic")
        if (bc_left is not None or bc_right is not None) and not periodic:
            raise ValueError(
                "order=4 只接受周期 bc；Dirichlet/Neumann 反射 ghost "
                "精度不够（见 docstring），请不传 bc 走单边闭合，"
                "或用 order=2 + ghost")
        if periodic:
            if n < 5:
                raise ValueError(f"axis 方向只有 {n} 个点，至少需要 5 个")
            p = jnp.moveaxis(
                fill_ghost(f, h, bc_left, bc_right, axis=axis, width=2), axis, 0)
            out = (-p[:-4] + 16 * p[1:-3] - 30 * p[2:-2]
                   + 16 * p[3:-1] - p[4:]) / (12 * h ** 2)
            return jnp.moveaxis(out, 0, axis)
        if n < 6:
            raise ValueError(f"axis 方向只有 {n} 个点，至少需要 6 个")
        out = jnp.empty_like(g)
        out = out.at[2:-2].set(
            (-g[:-4] + 16 * g[1:-3] - 30 * g[2:-2]
             + 16 * g[3:-1] - g[4:]) / (12 * h ** 2))
        # i=1 偏置闭合（f_0..f_5），右端镜像（系数反序，偶导数不变号）。
        out = out.at[1].set(
            sum(c * g[i] for i, c in enumerate(_SECOND_BIASED_4)) / h ** 2)
        out = out.at[-2].set(
            sum(c * g[-1 - i] for i, c in enumerate(_SECOND_BIASED_4)) / h ** 2)
        out = out.at[0].set(
            sum(c * g[i] for i, c in enumerate(_SECOND_ONE_SIDED_4)) / h ** 2)
        out = out.at[-1].set(
            sum(c * g[-1 - i] for i, c in enumerate(_SECOND_ONE_SIDED_4)) / h ** 2)
        return jnp.moveaxis(out, 0, axis)

    # order == 2：先按 bc 填充（没给 bc 的一侧先随便填，
    # 边界行随后用单边闭合覆盖），再统一滑模板。
    if n < 4:
        raise ValueError(f"axis 方向只有 {n} 个点，至少需要 4 个")
    pad_left = bc_left if bc_left is not None else ("periodic",)
    pad_right = bc_right if bc_right is not None else ("periodic",)
    p = jnp.moveaxis(
        fill_ghost(f, h, pad_left, pad_right, axis=axis, width=1,
                   neumann_order=neumann_order), axis, 0)
    out = (p[:-2] - 2 * p[1:-1] + p[2:]) / h ** 2
    if bc_left is None:
        out = out.at[0].set(
            sum(c * g[i] for i, c in enumerate(_SECOND_ONE_SIDED_2)) / h ** 2)
    if bc_right is None:
        out = out.at[-1].set(
            sum(c * g[-1 - i] for i, c in enumerate(_SECOND_ONE_SIDED_2)) / h ** 2)
    return jnp.moveaxis(out, 0, axis)
