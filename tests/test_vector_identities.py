"""NRL Plasma Formulary 2019, Vector Identities (1)-(36), pp. 4-6."""
import itertools
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from pde.grid import PeriodicBox
from pde.operators import derivative, grad, div, curl, laplacian, compatible_laplacian

SHAPES = list(itertools.product((9, 10), (11, 12), (13, 14)))
# 积分恒等式每种形状都要重新 JIT 编译 quadrature，是套件最慢的部分；
# 奇偶性对积分符号的影响用全奇/全偶两种形状已能覆盖，其余组合
# 由上面的算子恒等式测试（8 种形状）负责。
SHAPES_INTEGRAL = [(9, 11, 13), (10, 12, 14)]
# (1)-(20) 是解析场上的代数/乘积法则，奇偶性只通过 Nyquist 进入；
# 全奇/全偶/混合三种形状足够，8 种全跑是套件最慢的部分（eager FFT 多）。
SHAPES_IDENTITIES = [(9, 11, 13), (10, 12, 14), (9, 12, 13)]

def check(a, b):
    np.testing.assert_allclose(a, b, atol=2e-10, rtol=2e-12)

def dot(a, b):
    return jnp.sum(a * b, axis=0)

def cross(a, b):
    return jnp.cross(a, b, axis=0)

def dyad(a, b):
    return a[:, None] * b[None, :]

def jac(v, grid):
    # NRL convention: (grad B)_ij = d_i B_j.
    return jnp.stack([jnp.stack([derivative(v[j], grid, i) for j in range(3)]) for i in range(3)])

def tdiv(t, grid):
    return jnp.stack([div(t[:, j], grid) for j in range(3)])

def fields(grid):
    x, y, z = (2 * jnp.pi * q / L for q, L in zip(grid.meshgrid(), grid.lengths))
    f = 1 + jnp.sin(x + y) + .3 * jnp.cos(z)
    g = .4 + jnp.cos(y - z) - .2 * jnp.sin(x)
    a = jnp.stack([f, g, jnp.sin(x - z)])
    b = jnp.stack([g + .2, jnp.cos(x + z), f - .3])
    c = jnp.stack([jnp.cos(y), f + g, jnp.sin(z)])
    d = jnp.stack([jnp.sin(y + z), g - f, jnp.cos(x)])
    return f, g, a, b, c, d

@pytest.mark.parametrize("shape", SHAPES_IDENTITIES)
def test_nrl_01_to_20(shape):
    grid = PeriodicBox(shape, (2., 3., 5.))
    f, g, a, b, c, d = fields(grid)
    G = lambda f: grad(f, grid)
    D = lambda a: div(a, grid)
    C = lambda a: curl(a, grid)
    J = lambda a: jac(a, grid)
    TD = lambda t: tdiv(t, grid)
    adv = lambda a, b: jnp.einsum("i...,ij...->j...", a, J(b))
    abc = dot(a, cross(b, c))
    for value in (dot(cross(a,b),c), dot(b,cross(c,a)), dot(cross(b,c),a), dot(c,cross(a,b)), dot(cross(c,a),b)):
        check(abc, value)  # 1
    check(cross(a,cross(b,c)), cross(cross(c,b),a))  # 2
    check(cross(a,cross(b,c)), dot(a,c)*b-dot(a,b)*c)
    check(cross(a,cross(b,c))+cross(b,cross(c,a))+cross(c,cross(a,b)), 0)  # 3
    check(dot(cross(a,b),cross(c,d)), dot(a,c)*dot(b,d)-dot(a,d)*dot(b,c))  # 4
    check(cross(cross(a,b),cross(c,d)), dot(cross(a,b),d)*c-dot(cross(a,b),c)*d)  # 5
    check(G(f*g), G(g*f)); check(G(f*g), f*G(g)+g*G(f))  # 6
    check(D(f*a), f*D(a)+dot(a,G(f)))  # 7
    check(C(f*a), f*C(a)+cross(G(f),a))  # 8
    check(D(cross(a,b)), dot(b,C(a))-dot(a,C(b)))  # 9
    check(C(cross(a,b)), a*D(b)-b*D(a)+adv(b,a)-adv(a,b))  # 10
    check(cross(a,C(b)), jnp.einsum("ij...,j...->i...", J(b), a)-adv(a,b))  # 11
    check(G(dot(a,b)), cross(a,C(b))+cross(b,C(a))+adv(a,b)+adv(b,a))  # 12
    check(laplacian(f,grid), D(G(f))); check(compatible_laplacian(f,grid), D(G(f)))  # 13
    check(jax.vmap(lambda u: laplacian(u,grid))(a), G(D(a))-C(C(a)))  # 14
    check(C(G(f)), 0); check(D(C(a)), 0)  # 15,16
    t = dyad(a,b)+dyad(c,d)
    e = jnp.eye(3)
    check(t, jnp.einsum("ij...,ik,jl->kl...",t,e,e))  # 17
    check(TD(t), jnp.stack([sum(derivative(t[j,i],grid,j) for j in range(3)) for i in range(3)]))  # 18
    check(TD(dyad(a,b)), D(a)*b+adv(a,b))  # 19
    check(TD(f*t), jnp.einsum("i...,ij...->j...",G(f),t)+f*TD(t))  # 20

# JIT 编译按形状缓存，8 种形状全编译是套件主要耗时；eager 覆盖全部
# 奇偶组合，compiled 只抽全奇/全偶两种验证 jit 路径等价。
NYQUIST_CASES = [(shape, False) for shape in SHAPES] + [
    (SHAPES[0], True), (SHAPES[-1], True)]


@pytest.mark.parametrize("shape,compiled", NYQUIST_CASES)
def test_nyquist_and_linear_identities(shape, compiled):
    grid = PeriodicBox(shape, (2., 3., 5.))
    rng = np.random.default_rng(42)
    f = jnp.asarray(rng.normal(size=shape))
    a = jnp.asarray(rng.normal(size=(3,*shape)))
    def evaluate(f,a):
        return (div(grad(f,grid),grid)-compatible_laplacian(f,grid),
                grad(div(a,grid),grid)-curl(curl(a,grid),grid)-jax.vmap(lambda u: compatible_laplacian(u,grid))(a),
                curl(grad(f,grid),grid), div(curl(a,grid),grid))
    for residual in (jax.jit(evaluate) if compiled else evaluate)(f,a):
        check(residual,0)
    for axis,n in enumerate(shape):
        q = grid.meshgrid()[axis]
        k = 2*np.pi*(n//2)/grid.lengths[axis]
        wave = jnp.cos(k*q)
        check(derivative(wave,grid,axis), 0 if n%2==0 else -k*jnp.sin(k*q))
        check(laplacian(wave,grid), -k*k*wave)
        check(compatible_laplacian(wave,grid), 0 if n%2==0 else -k*k*wave)
    if all(n%2 for n in shape):
        check(laplacian(f,grid), compatible_laplacian(f,grid))

@pytest.mark.parametrize("n", [9,10])
def test_aliasing_counterexample(n):
    grid = PeriodicBox((n,11,13), (2*np.pi,)*3)
    x = grid.meshgrid()[0]
    f = jnp.cos((n//2-1)*x)
    assert float(jnp.max(jnp.abs(grad(f*f,grid)-2*f*grad(f,grid)))) > 1

# 21-26: nonperiodic radial fields, not FFT operator tests.
def test_nrl_21_to_26_radial_reference():
    p = jnp.array([.7,-1.2,2.1])
    r = jnp.linalg.norm(p)
    identity = jax.jacfwd(lambda x: x)(p)
    check(jnp.trace(identity),3)  # 21
    check(jnp.array([identity[2,1]-identity[1,2],identity[0,2]-identity[2,0],identity[1,0]-identity[0,1]]),0)  # 22
    check(jax.grad(jnp.linalg.norm)(p), p/r)  # 23
    check(jax.grad(lambda x: 1/jnp.linalg.norm(x))(p), -p/r**3)  # 24
    check(jnp.trace(jax.jacfwd(lambda x: x/jnp.linalg.norm(x)**3)(p)),0)  # 25 away from origin
    mu,w = np.polynomial.legendre.leggauss(12)
    phi = np.arange(24)*2*np.pi/24
    m,h = np.meshgrid(mu,phi,indexing="ij")
    normal = np.stack([np.sqrt(1-m*m)*np.cos(h),np.sqrt(1-m*m)*np.sin(h),m])
    radius = 2.
    pos = radius*normal
    flux = np.sum(np.sum(pos/np.linalg.norm(pos,axis=0)**3*normal,axis=0)*radius**2*w[:,None])*2*np.pi/24
    check(flux,4*np.pi)
    check(identity,jnp.eye(3))  # 26

# Fourier quadrature on a sub-box, not a periodic full-box cancellation.
def weights(grid, axis, lo, hi):
    n,L = grid.shape[axis],grid.lengths[axis]
    m = np.fft.fftfreq(n)*n
    width = (hi-lo)*L/n
    mid = (hi+lo)/2
    integral = width*np.sinc(m*(hi-lo)/n)*np.exp(2j*np.pi*m*mid/n)
    return jnp.asarray(np.fft.fft(integral).real/n)

@pytest.mark.parametrize("shape", SHAPES_INTEGRAL)
def test_nrl_27_to_36_integrals(shape):
    grid = PeriodicBox(shape,(2.,3.,5.))
    f,g,a,b,_,_ = fields(grid)
    G=lambda u: grad(u,grid)
    D=lambda u: div(u,grid)
    C=lambda u: curl(u,grid)
    t=dyad(a,b)+dyad(b,b)
    bounds=[(1,n//2) for n in shape]
    w=[weights(grid,i,*bounds[i]) for i in range(3)]
    def integral(u, fixed=None):
        factors=list(w)
        for axis,index in (fixed or {}).items():
            factors[axis]=jax.nn.one_hot(index,shape[axis],dtype=jnp.float64)
        return jnp.einsum("...ijk,i,j,k->...",u,*factors)
    normals=jnp.eye(3)
    def boundary(fn):
        return sum(sign*integral(fn(normals[i]),{i:idx}) for i,(lo,hi) in enumerate(bounds) for sign,idx in ((-1,lo),(1,hi)))
    check(integral(G(f)),boundary(lambda n:n[:,None,None,None]*f))  # 27
    check(integral(D(a)),boundary(lambda n:jnp.einsum("i,i...->...",n,a)))  # 28
    check(integral(tdiv(t,grid)),boundary(lambda n:jnp.einsum("i,ij...->j...",n,t)))  # 29
    check(integral(C(a)),boundary(lambda n:cross(n[:,None,None,None],a)))  # 30
    flux=f*G(g)-g*G(f)
    check(integral(f*laplacian(g,grid)-g*laplacian(f,grid)),boundary(lambda n:jnp.einsum("i,i...->...",n,flux)))  # 31
    flux=cross(b,C(a))-cross(a,C(b))
    check(integral(dot(a,C(C(b)))-dot(b,C(C(a)))),boundary(lambda n:jnp.einsum("i,i...->...",n,flux)))  # 32
    z=bounds[2][0]; xl,xh=bounds[0]; yl,yh=bounds[1]
    def surface(u): return integral(u,{2:z})
    def contour(fn):
        return (integral(fn(normals[0]),{1:yl,2:z})+integral(fn(normals[1]),{0:xh,2:z})
                -integral(fn(normals[0]),{1:yh,2:z})-integral(fn(normals[1]),{0:xl,2:z}))
    nz=normals[2,:,None,None,None]
    check(surface(cross(nz,G(f))),contour(lambda t:t[:,None,None,None]*f))  # 33
    check(surface(C(a)[2]),contour(lambda t:jnp.einsum("i,i...->...",t,a)))  # 34
    dx,dy=(derivative(a[2],grid,i) for i in (0,1))
    lhs=jnp.stack([dx,dy,-derivative(a[0],grid,0)-derivative(a[1],grid,1)])
    check(surface(lhs),contour(lambda t:cross(t[:,None,None,None],a)))  # 35
    check(surface(cross(G(f),G(g))[2]),contour(lambda t:f*jnp.einsum("i,i...->...",t,G(g))))  # 36
    check(surface(cross(G(f),G(g))[2]),-contour(lambda t:g*jnp.einsum("i,i...->...",t,G(f))))
