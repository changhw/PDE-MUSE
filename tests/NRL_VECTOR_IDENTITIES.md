# NRL vector identities validation

Reference: A. S. Richardson, 2019 NRL Plasma Formulary, printed pp. 4–6, equations (1)–(36).

- (1)–(5): pointwise vector algebra.
- (6)–(12), (19)–(20): product rules on resolved trigonometric fields; not exact on arbitrary aliased collocation products. Explicit counterexamples for odd and even grids are included.
- (13)–(16): compatible linear identities, also tested on broadband random fields across all eight axis parity combinations, eager and JIT. Standard laplacian agrees with div(grad) only when Nyquist contributions vanish. Direct spectral diffusion retains Nyquist damping; compatible_laplacian does not. Do not silently substitute one for the other. The first-derivative convention is for real fields.
- (17)–(20): tensor convention T_ij with divergence sum_j d_j T_ji; test-local tensor helpers are not a production tensor API.
- (21)–(26): nonperiodic radial reference using JAX autodiff away from the origin; (25) additionally checks sphere flux 4*pi, not a pointwise delta evaluation or periodic Poisson solve. A single uncompensated delta is incompatible with periodic divergence.
- (27)–(36): Fourier quadrature on a proper rectangular subvolume and oriented open face/contour, not a trivial full-period zero integral. Quadrature is test-local, not a production integration API.

Run `PYTHONPATH=src JAX_PLATFORMS=cpu python -m pytest -q`. GPU and production nonlinear dealiasing are outside this PR. No claim that all continuum identities hold for arbitrary grid data.
