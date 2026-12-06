import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt

N = 128
dx = 1.0 / N
dt = dx
epsilon = dx

def main(tfinal):
    # Setup parameters
    nsteps = round(tfinal / dt)

    x = (np.arange(N) + 0.5) * dx
    X, Y = np.meshgrid(x, x)

    def triangle(p1, p2, p3):
        def side(a, b):
            return (b[0]-a[0])*(Y-a[1]) - (b[1]-a[1])*(X-a[0])
        d1, d2, d3 = side(p1, p2), side(p2, p3), side(p3, p1)
        return ((d1 >= 0) & (d2 >= 0) & (d3 >= 0)) | ((d1 <= 0) & (d2 <= 0) & (d3 <= 0))

    def circle(cx, cy, r):
        return (X - cx)**2 + (Y - cy)**2 <= r

    def thick_equation(f, x0, x1, w):
        return (X>=x0)&(X<=x1)&(np.abs(Y-f(X))<=w)

    head = circle(0.5, 0.45, 0.16)
    ears = triangle((0.1, 0.95), (0.35, 0.825), (0.123, 0.58775)) | triangle((0.9, 0.95), (0.65, 0.825), (0.875, 0.6025))
    inner_ears = triangle((0.17, 0.67), (0.15, 0.88), (0.3, 0.8)) | triangle((0.69, 0.80), (0.85,0.87), (0.837, 0.6025))
    pupils = circle(0.3, 0.5, 1/400) | circle(0.7, 0.5, 1/400)
    left_eye = (Y<=(-(25/6)*(X - 0.3)**2 + 0.55)) & (25/6 * (X-0.3)**2 + 0.45 <= Y)
    right_eye = (Y<=(-(25/6)*(X - 0.7)**2 + 0.55)) & (25/6 * (X-0.7)**2 + 0.45 <= Y)
    nose = triangle((0.5, 0.32), (0.44, 0.37), (0.557, 0.37))
    mouth = thick_equation(lambda u: 0.2*np.exp(5*u - 2.5) + 0.12, 0.36, 0.5, 0.01) | thick_equation(lambda u: 0.2*np.exp(2.5-5*u) + 0.12, 0.5, 0.64, 0.01)

    cat = ((head|ears) & ~(left_eye|right_eye) & ~mouth & ~nose & ~inner_ears)|pupils
    U = np.where(cat,1.0,-1.0).ravel()

    # Finite difference matrix for Laplacian
    e = np.ones(N)
    oneD = sp.diags([e[:-1], -2 * e, e[:-1]], [-1, 0, 1], format='lil')
    oneD[0, 0] = -1
    oneD[N-1, N-1] = -1
    oneD = oneD.tocsr() / dx**2

    # Kronecker product to create 2D Laplacian
    I = sp.identity(N, format='csr')
    L = sp.kron(I, oneD) + sp.kron(oneD, I)
    L = L.tocsc()

    # Backward-Euler matrix for step 1
    A = (sp.identity(N * N) - dt * epsilon**2 * L).tocsc()
    solve = spla.factorized(A)

    # phi ode function
    def phiODE(phi0, t):
        return phi0 / np.sqrt(phi0**2 + (1 - phi0**2) * np.exp(-2 * t))

    # Time-stepping loop
    time = np.zeros(nsteps + 1)
    mass = np.zeros(nsteps + 1)
    mass[0] = U.sum() * dx**2 # intial condition using the integral
    U0 = U.sum()


    for n in range(1, nsteps + 1):
        Ustar = solve(U)
        Uss = phiODE(Ustar, dt)
        Fsqrt = 0.5 * (Uss ** 2 - 1)
        beta = (1 / dt) * ((U0 - Uss.sum()) / Fsqrt.sum())
        U = dt * beta * Fsqrt + Uss
        time[n] = n * dt
        mass[n] = U.sum() * dx**2
    return U

tfinals = [0.0, 1.0, 5.0, 10.0, 20.0, 50.0]
U_results = [main(tfinal) for tfinal in tfinals]

x = (np.arange(N) + 0.5) * dx
fig, axs = plt.subplots(2, 3, figsize=(12, 7.5), layout="constrained")

for tfinal, U, ax in zip(tfinals, U_results, axs.flat):
    im = ax.pcolormesh(x, x, U.reshape(N, N), cmap="viridis", vmin=-1, vmax=1, shading="auto")
    ax.set_aspect("equal")
    ax.set_title(f"t = {tfinal:g}")

fig.colorbar(im, ax=axs, shrink=0.8, label=r"$\phi$")
plt.show()