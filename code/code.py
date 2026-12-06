import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import matplotlib.pyplot as plt

# Setup parameters
N = 128
dx = dt = 1.0 / N
epsilon = dx
tfinal = 50.0
nsteps = round(tfinal / dt)

# Random initial condition
rng = np.random.default_rng(0)
U = epsilon * rng.standard_normal(N * N)
U = U - U.mean()
UMod = U.copy()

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

timeMod = np.zeros(nsteps + 1)
massMod = np.zeros(nsteps + 1)
massMod[0] = U.sum() * dx**2
U0Mod = U.sum()


for n in range(1, nsteps + 1):
    Ustar = solve(U)
    U = phiODE(Ustar, dt)
    time[n] = n * dt
    mass[n] = U.sum() * dx**2

for n in range(1, nsteps + 1):
    UstarMod = solve(UMod)
    Uss = phiODE(UstarMod, dt)
    Fsqrt = 0.5 * (Uss ** 2 - 1)
    beta = (1 / dt) * ((U0Mod - Uss.sum()) / Fsqrt.sum())
    UMod = dt * beta * Fsqrt + Uss
    timeMod[n] = n * dt
    massMod[n] = UMod.sum() * dx**2


# Plotting results 
"""
x = (np.arange(N) + 0.5) * dt
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 6))

im = ax1.pcolormesh(x, x, U.reshape(N, N), cmap="viridis", vmin=-1, vmax=1, shading="auto")
ax1.set_aspect("equal")
ax1.set_title(f"t = {tfinal:g}")
fig.colorbar(im, ax=ax1)

ax2.plot(time, mass)
ax2.set_xlabel("time (s)")
ax2.set_ylabel(r"$\int \phi (x,y,t) \, dx\, dy$")
ax2.set_title("Total mass")

plt.tight_layout()
plt.show()
"""
plt.plot(time, mass, label="Original Method")
plt.plot(timeMod, massMod, label="Modified Method")
plt.xlabel("time (s)")
plt.ylabel(r"$\int \phi (x,y,t) \, dx\, dy$")
plt.legend()
plt.title("Total mass comparison between original and modified methods")
plt.show()