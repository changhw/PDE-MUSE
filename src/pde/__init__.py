"""Generic PDE layer: grids, differential operators, time stepping."""
import jax

# MHD 里物理量跨度大、扰动又小，float32 的 ~1e-7 相对精度不够用，
# 所以全程 float64。注意这行必须在创建任何数组之前执行。
jax.config.update("jax_enable_x64", True)
