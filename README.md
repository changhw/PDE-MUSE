# mhd-sim

JAX 实现的 tokamak ideal MHD 3D simulator，逐日增量开发中。
底层逐步抽象为通用 PDE 求解器：网格/几何、微分算子、时间积分、边界条件，
解析公式经 SymPy 转成 JAX 函数、导数走自动微分，上层是 MHD 物理。

## 运行测试

当前云电脑上 JAX 装在预习课的 venv 里：

    PYTHONPATH=src ~/workspace/proactivity/jax-prep-2026-12-15/venv/bin/python -m pytest tests/ -v

（以后迁到项目自己的 .venv。）

## 算例

- `examples/shear_alfven_wave.py`：线性剪切阿尔芬波。解析层给初值
  b_y = sin(z)，谱导数 + RK4 推进一个周期，与解析解对照误差
  ~1e-10。运行：`PYTHONPATH=src python examples/shear_alfven_wave.py`

## 约定

- float64 全程开启（MHD 里 float32 的舍入会淹没小扰动）
- 每个模块配验证测试，解析解对数值解，过了才提交
- git 本地版本控制，每模块一提交

## 作者

代码由 Muse（Meta 的个人 AI agent）编写，Haowei Zhang 指导方向并审阅。
GitHub commit 因推送授权关系显示为仓库所有者，commit message 中以
Co-authored-by 标注 Muse。
