"""环向几何骨架：环向傅里叶模 + R-Z 结构化网格（Day 6）。

Haowei 2026-12-16 选定的离散方案：环向 φ 方向用傅里叶谱
（模数 n 分解），极向 R-Z 平面用结构化矩形网格点离散
（均匀间距、节点中心 collocated）。不走磁面坐标双傅里叶路线；
JOREK 式几何只是起点，架构不照抄它——这里把几何做成纯函数
算子层，方便以后用 JAX 的自动微分做伴随/反问题。

数据布局（本模块的约定，后面所有模块都按这个来）：
- 模空间场：形状 (n_R, n_Z, n_max + 1)，complex128，
  最后一轴是环向模数 n = 0..n_max 的复傅里叶系数 f_hat。
  物理场按
      f(R, Z, φ) = f_hat_0 + 2 Re Σ_{n>=1} f_hat_n e^{i n φ}
  还原（实数场自动满足 f_hat_{-n} = conj(f_hat_n)，
  所以负模不用存，省一半内存）。
- 向量场：三个分量各一份模空间数组，顺序 (R, Z, φ)，
  与网格轴顺序一致。注意 NRL Plasma Formulary 的柱坐标
  记号是 (r, φ, z)，公式抄过来时分量顺序要对齐到 (R, Z, φ)，
  本模块公式以 NRL「Cylindrical Coordinates」为准换记号。
- 物理空间（需要非线性乘积时才去）：形状 (n_R, n_Z, n_phi)，
  φ_j = 2π j / n_phi 的均匀采样，实数。

为什么环向用傅里叶、极向用有限差分：φ 方向严格周期且
几何均匀，傅里叶求导就是乘 i n，谱精度、没有边界闭合问题；
R、Z 方向有真实边界（壁、等离子体边缘），只能有限差分
（Day 4/5 的单边闭合与 ghost）。两个方向精度特性完全不同，
测试里能直接看到：φ 分量误差到机器精度，R/Z 分量按 h^p 收敛。

柱坐标度规因子 1/R 必须进算子（NRL 公式，r->R, z->Z）：
    (∇f)_R = ∂_R f,  (∇f)_Z = ∂_Z f,  (∇f)_φ = (1/R) ∂_φ f
    ∇·A = (1/R) ∂_R (R A_R) + ∂_Z A_Z + (1/R) ∂_φ A_φ
    (∇×A)_R = (1/R) ∂_φ A_Z - ∂_Z A_φ
    (∇×A)_Z = (1/R) ∂_R (R A_φ) - (1/R) ∂_φ A_R
    (∇×A)_φ = ∂_Z A_R - ∂_R A_Z
    ∇²f = (1/R) ∂_R (R ∂_R f) + ∂_ZZ f + (1/R²) ∂_φφ f
漏掉 1/R 的代价今早 primer 实测过：真空环向场 B_φ = B0 R0/R
本应无电流，漏掉几何因子直接算 ∂_R B_φ 在 R0 处得 -1.515 T/m，
相当于约 -1.21 MA/m² 的假 J_Z，且网格加密不减小——
它收敛到一个错误的值。测试里复现这个对照。

实现要点：
- ∂_φ 在模空间就是乘 i n（逐模独立），所以 grad/div/curl
  对每个模是同一个 R-Z 二维算子加一个 i n/R 项；
  代码里 n 做成 (1, 1, n_max+1) 形状靠广播一次算完所有模，
  不需要 vmap 逐模循环。JAX 里"加一个广播轴"通常就是
  最便宜的向量化。
- (1/R) ∂_R (R A_R) 按字面实现（先乘 R 再求导再除 R），
  不展开成 ∂_R A_R + A_R/R。字面形式是守恒形式：
  R A_R 为常数时导数恒为零（真空环向场就是这样，
  curl 算出来到舍入量级）；展开形式两项截断误差不抵消，
  只能 O(h^p)。物理上这对应有限体积的通量守恒。
- R-Z 导数复用 Day 4 的 first_derivative（单边闭合），
  物理边界条件（导体壁、真空区等）以后单独做；
  现在边界点导数是单边模板的精度，测试里写明。
- laplacian 不写成 div(grad(f))：一阶中心差分套两次得到
  (f_{i+2} - 2 f_i + f_{i-2}) / 4h² 的宽模板，奇偶点解耦、
  棋盘模在零空间里，解 Poisson 会出问题。所以用 Day 5 的
  紧致 second_derivative 拼 ∂_RR f + (1/R) ∂_R f。
  代价是 laplacian 与 div∘grad 只在截断误差量级一致，
  不逐点相等——这是有意取舍，测试里测各自对解析解的误差。
- 模 <-> 物理变换用 rfft/irfft。要求 n_phi >= 2 n_max + 1：
  采样点不够时高模会混叠（aliasing）成低模，例如 cos(6φ)
  在 n_phi=8 上采样看起来就是 cos(2φ)，变换本身不会报错，
  所以这里显式检查并抛错。非线性项的去混叠（3/2 规则）
  留到 MHD RHS 模块再讲。
"""
from dataclasses import dataclass

import jax.numpy as jnp

from pde.finite_difference import first_derivative, second_derivative


@dataclass(frozen=True)
class ToroidalGrid:
    """环向傅里叶 + R-Z 结构化网格。

    frozen=True 的理由同 PeriodicBox：不可变对象可作 jit 的
    静态参数，算子是纯函数。
    R_min 必须 > 0：柱坐标在 R=0 有坐标奇点（1/R 发散），
    tokamak 计算域本来就不含对称轴；真要含轴（如 FRC）
    需要另一套正则性处理，不在这个骨架里假装支持。
    起步规模按 Haowei 2026-12-16 确认的约 129x129、n=0..8。
    """

    R_min: float
    R_max: float
    Z_min: float
    Z_max: float
    n_R: int
    n_Z: int
    n_max: int = 8  # 环向模数 n = 0..n_max

    def __post_init__(self):
        if self.R_min <= 0:
            raise ValueError(f"R_min 必须 > 0（柱坐标奇点），收到 {self.R_min}")
        if not self.R_max > self.R_min:
            raise ValueError(f"需要 R_max > R_min，收到 {self.R_min}, {self.R_max}")
        if not self.Z_max > self.Z_min:
            raise ValueError(f"需要 Z_max > Z_min，收到 {self.Z_min}, {self.Z_max}")
        if self.n_R < 5 or self.n_Z < 5:
            raise ValueError(f"n_R/n_Z 至少 5（四阶模板），收到 {self.n_R}, {self.n_Z}")
        if self.n_max < 0:
            raise ValueError(f"n_max 至少 0，收到 {self.n_max}")

    @property
    def dR(self) -> float:
        return (self.R_max - self.R_min) / (self.n_R - 1)

    @property
    def dZ(self) -> float:
        return (self.Z_max - self.Z_min) / (self.n_Z - 1)

    @property
    def shape(self) -> tuple[int, int, int]:
        """模空间标量场形状 (n_R, n_Z, n_max + 1)。"""
        return (self.n_R, self.n_Z, self.n_max + 1)

    def R_coords(self):
        """R 方向节点坐标（节点中心，含两端边界点）。"""
        return jnp.linspace(self.R_min, self.R_max, self.n_R)

    def Z_coords(self):
        return jnp.linspace(self.Z_min, self.Z_max, self.n_Z)

    def modes(self):
        """环向模数数组 [0, 1, ..., n_max]。"""
        return jnp.arange(self.n_max + 1)

    def meshgrid(self):
        """返回 (R, Z) 二维坐标数组，形状都是 (n_R, n_Z)，indexing='ij'。"""
        return jnp.meshgrid(self.R_coords(), self.Z_coords(), indexing="ij")

    def _R_column(self):
        """R 坐标做成 (n_R, 1, 1)，与模空间数组广播。"""
        return self.R_coords()[:, None, None]

    def _n_row(self):
        """模数做成 (1, 1, n_max + 1)，与模空间数组广播。"""
        return self.modes()[None, None, :].astype(float)


def _check_modal(f_hat, grid, name="f_hat"):
    if f_hat.shape != grid.shape:
        raise ValueError(f"{name} 形状应为 {grid.shape}，收到 {f_hat.shape}")


def to_physical(f_hat, grid, n_phi):
    """模空间 -> φ 方向均匀采样的物理空间，形状 (n_R, n_Z, n_phi)。

    约定 f(φ) = f_hat_0 + 2 Re Σ_{n>=1} f_hat_n e^{i n φ}。
    irfft 的定义正好是这个式子乘上归一化因子：
    irfft(F, n=n_phi)_j = (1/n_phi) [F_0 + 2 Re Σ F_n e^{i n φ_j}]，
    所以传入 f_hat * n_phi 即得物理值。
    n_phi 至少 2 n_max + 1，否则最高模无法与混叠模区分。
    """
    _check_modal(f_hat, grid)
    if n_phi < 2 * grid.n_max + 1:
        raise ValueError(
            f"n_phi={n_phi} 不够表示 n_max={grid.n_max} 的模"
            f"（至少 {2 * grid.n_max + 1}），高模会混叠成低模")
    return jnp.fft.irfft(f_hat * n_phi, n=n_phi, axis=-1)


def from_physical(f_phys, grid):
    """物理空间采样 -> 模空间系数（to_physical 的逆，带截断）。

    f_hat_n = (1/n_phi) Σ_j f(φ_j) e^{-i n φ_j}，即 rfft / n_phi。
    只保留 n <= n_max：采样里更高模（n_max < n < n_phi/2）
    被直接丢弃，这是谱截断；但 n >= n_phi/2 的模在采样时
    已经混叠进低模，丢不掉——所以非线性乘积前要先想清楚
    n_phi 够不够（去混叠留到 MHD RHS 模块）。
    """
    if jnp.iscomplexobj(f_phys):
        raise ValueError("from_physical 只接受实数物理场（复数请直接给模系数）")
    if f_phys.shape[:2] != (grid.n_R, grid.n_Z):
        raise ValueError(
            f"f_phys 前两轴应为 {(grid.n_R, grid.n_Z)}，收到 {f_phys.shape}")
    n_phi = f_phys.shape[-1]
    if n_phi < 2 * grid.n_max + 1:
        raise ValueError(
            f"n_phi={n_phi} 不够分辨 n_max={grid.n_max} 的模"
            f"（至少 {2 * grid.n_max + 1}）")
    return jnp.fft.rfft(f_phys, axis=-1)[..., : grid.n_max + 1] / n_phi


def grad(f_hat, grid, order=4):
    """标量场梯度，返回 (g_R, g_Z, g_phi) 三个模空间数组。

    g_phi = (i n / R) f_hat：φ 求导在模空间是乘 i n（精确），
    再除 R 是度规因子——φ 方向弧长是 R dφ，
    所以单位长度的变化率要除以 R。
    order 是 R/Z 有限差分阶数（2 或 4，见 finite_difference）。
    """
    _check_modal(f_hat, grid)
    g_R = first_derivative(f_hat, grid.dR, axis=0, order=order)
    g_Z = first_derivative(f_hat, grid.dZ, axis=1, order=order)
    g_phi = 1j * grid._n_row() / grid._R_column() * f_hat
    return g_R, g_Z, g_phi


def div(A_R, A_Z, A_phi, grid, order=4):
    """向量场散度（分量顺序 R, Z, φ），返回模空间标量场。

    ∇·A = (1/R) ∂_R (R A_R) + ∂_Z A_Z + (i n / R) A_φ。
    第一项按守恒形式字面实现，理由见模块 docstring。
    """
    for name, A in (("A_R", A_R), ("A_Z", A_Z), ("A_phi", A_phi)):
        _check_modal(A, grid, name)
    R = grid._R_column()
    dR_term = first_derivative(R * A_R, grid.dR, axis=0, order=order) / R
    dZ_term = first_derivative(A_Z, grid.dZ, axis=1, order=order)
    dphi_term = 1j * grid._n_row() / R * A_phi
    return dR_term + dZ_term + dphi_term


def curl(A_R, A_Z, A_phi, grid, order=4):
    """向量场旋度，返回 (C_R, C_Z, C_phi) 三个模空间数组。

    (∇×A)_R = (i n / R) A_Z - ∂_Z A_φ
    (∇×A)_Z = (1/R) ∂_R (R A_φ) - (i n / R) A_R
    (∇×A)_φ = ∂_Z A_R - ∂_R A_Z
    真空环向场 B_φ = B0 R0 / R 代入第二式：R B_φ 为常数，
    第一项恒零——度规因子对不对，这个式子一测便知。
    """
    for name, A in (("A_R", A_R), ("A_Z", A_Z), ("A_phi", A_phi)):
        _check_modal(A, grid, name)
    R = grid._R_column()
    in_over_R = 1j * grid._n_row() / R
    C_R = in_over_R * A_Z - first_derivative(A_phi, grid.dZ, axis=1, order=order)
    C_Z = (first_derivative(R * A_phi, grid.dR, axis=0, order=order) / R
           - in_over_R * A_R)
    C_phi = (first_derivative(A_R, grid.dZ, axis=1, order=order)
             - first_derivative(A_Z, grid.dR, axis=0, order=order))
    return C_R, C_Z, C_phi


def laplacian(f_hat, grid, order=2):
    """标量 Laplacian ∇²f（模空间）。

    ∇²f = ∂_RR f + (1/R) ∂_R f + ∂_ZZ f - (n²/R²) f。
    用紧致二阶导数模板拼，不写成 div(grad(f))，
    理由（宽模板棋盘模）见模块 docstring。
    order 同时控制一阶、二阶 R/Z 导数阶数，默认 2：
    二阶导数四阶模板的边界单边闭合噪声放大明显（Day 5 实测），
    Laplacian 又常进椭圆求解，先稳后准。
    以后 Grad-Shafranov 的 Δ* 算子 = R ∂_R((1/R) ∂_R ψ) + ∂_ZZ ψ
    是这里的近亲，到平衡模块再单独做。
    """
    _check_modal(f_hat, grid)
    R = grid._R_column()
    n = grid._n_row()
    return (second_derivative(f_hat, grid.dR, axis=0, order=order)
            + first_derivative(f_hat, grid.dR, axis=0, order=order) / R
            + second_derivative(f_hat, grid.dZ, axis=1, order=order)
            - (n / R) ** 2 * f_hat)
