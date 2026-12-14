"""周期盒网格。

Day 1 先做最简单的三维周期盒 [0, Lx) x [0, Ly) x [0, Lz)，
谱方法求导在这种几何上是精确的（对带限函数），最适合验证算子。
环向几何以后在这个接口上扩展。
"""
from dataclasses import dataclass

import jax.numpy as jnp


@dataclass(frozen=True)
class PeriodicBox:
    """三维周期盒。frozen=True 让它成为不可变对象，
    可以安全地作为 jit 的静态参数（static_argnums）传入——
    JAX 的函数式风格要求输入不可变，状态变化靠返回新值。"""

    shape: tuple[int, int, int]          # (nx, ny, nz)
    lengths: tuple[float, float, float]  # (Lx, Ly, Lz)

    @property
    def spacing(self) -> tuple[float, float, float]:
        return tuple(L / n for L, n in zip(self.lengths, self.shape))

    def coordinates(self):
        """返回 (x, y, z) 三个一维坐标数组（不含右端点，周期盒约定）。"""
        return tuple(
            jnp.arange(n) * (L / n) for n, L in zip(self.shape, self.lengths)
        )

    def meshgrid(self):
        """返回 (X, Y, Z)，形状都是 (nx, ny, nz)，indexing='ij'。

        用 'ij' 而不是默认的 'xy'，这样数组轴顺序和 (x, y, z) 一一对应，
        后面写算子时不容易把轴搞混。
        """
        x, y, z = self.coordinates()
        return jnp.meshgrid(x, y, z, indexing="ij")

    def wavenumbers(self):
        """返回 (kx, ky, kz) 谱空间波数，顺序与 jnp.fft.fftn 的输出一致。

        fftfreq(n, d=dx) 给出的是 cycles/unit length，乘 2*pi 才是角波数。
        """
        return tuple(
            2.0 * jnp.pi * jnp.fft.fftfreq(n, d=L / n)
            for n, L in zip(self.shape, self.lengths)
        )
