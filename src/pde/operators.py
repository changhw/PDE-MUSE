"""周期盒上的谱微分算子：grad / div / curl / laplacian。

原理一句话：求导在傅里叶空间就是乘以 i*k，
    d/dx f  <->  i kx * f_hat
所以每个算子 = fftn -> 逐点乘 -> ifftn。对带限（解析）函数这是谱精度，
误差直接到机器精度量级，验证时能一眼看出对错。

JAX 写法要点：
- 所有函数都是纯函数（输入数组 -> 输出数组），没有原地修改，
  这样 jit 才能把整个算子编译成一个 XLA 程序。
- 向量场约定形状 (3, nx, ny, nz)，第一轴是分量。
- 只适用于实数场：偶数网格方向的 Nyquist 一阶导数置零，
  且结果取实部；复数场请勿直接使用。
"""
import jax.numpy as jnp


def _k_mesh(grid):
    """返回可广播的波数数组，形状为 (nx, 1, 1)、(1, ny, 1)、(1, 1, nz)。"""
    kx, ky, kz = grid.wavenumbers()
    return jnp.meshgrid(kx, ky, kz, indexing="ij", sparse=True)


def _first_k_mesh(grid):
    """实数场一阶导数：仅将偶数网格方向的 Nyquist 波数置零。"""
    ks = tuple(k.at[n // 2].set(0) if n % 2 == 0 else k
               for n, k in zip(grid.shape, grid.wavenumbers()))
    return jnp.meshgrid(*ks, indexing="ij", sparse=True)


def derivative(f, grid, axis):
    """沿 axis (0=x, 1=y, 2=z) 的一阶导数。"""
    k = _first_k_mesh(grid)[axis]
    return jnp.fft.ifftn(1j * k * jnp.fft.fftn(f)).real


def grad(f, grid):
    """标量场 -> 向量场 (3, nx, ny, nz)。"""
    f_hat = jnp.fft.fftn(f)
    return jnp.stack([
        jnp.fft.ifftn(1j * k * f_hat).real for k in _first_k_mesh(grid)
    ])


def div(v, grid):
    """向量场 (3, nx, ny, nz) -> 标量场。"""
    return sum(derivative(v[i], grid, axis=i) for i in range(3))


def curl(v, grid):
    """向量场 -> 向量场。curl 的每个分量是两个导数之差，
    直接复用 derivative，代码短且不容易写错符号。"""
    return jnp.stack([
        derivative(v[2], grid, axis=1) - derivative(v[1], grid, axis=2),
        derivative(v[0], grid, axis=2) - derivative(v[2], grid, axis=0),
        derivative(v[1], grid, axis=0) - derivative(v[0], grid, axis=1),
    ])


def laplacian(f, grid):
    """标准谱拉普拉斯算子：保留 Nyquist 二阶导数，用于扩散。"""
    kx, ky, kz = _k_mesh(grid)
    k2 = kx**2 + ky**2 + kz**2
    return jnp.fft.ifftn(-k2 * jnp.fft.fftn(f)).real


def compatible_laplacian(f, grid):
    """与 div(grad(f)) 相容；偶数方向 Nyquist 分量不受该方向扩散抑制。"""
    kx, ky, kz = _first_k_mesh(grid)
    k2 = kx**2 + ky**2 + kz**2
    return jnp.fft.ifftn(-k2 * jnp.fft.fftn(f)).real
