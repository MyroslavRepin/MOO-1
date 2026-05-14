import math

import matplotlib.pyplot as plt
import numpy as np

# Constants
ROCKET_LENGTH = 0.839
CG = 0.508
CP = 0.607
CNa = 7.429
d = 0.331
l = 0.257
F = 105
p = 1.225
a = 0.0056
delta_deg = 10


def CL(delta_deg):
    return CNa * math.radians(delta_deg)


def F_fin(p, v, CL, a):
    return 0.5 * p * v**2 * CL * a


def F_side(F, theta):
    return F * math.sin(math.radians(theta))


def t_side(F, theta, d):
    return F_side(F, theta) * d


def t_fin(p, v, delta_deg, a, l):
    return F_fin(p, v, CL(delta_deg), a) * l


# Grid
velocities = np.arange(1, 151)
thetas = np.arange(1, 11)
V, T = np.meshgrid(velocities, thetas)

Z_fin = np.vectorize(lambda v, t: t_fin(p, v, delta_deg, a, l))(V, T)
Z_side = np.vectorize(lambda v, t: t_side(F, t, d))(V, T)

# Plot
fig, axes = plt.subplots(1, 2, figsize=(14, 6), subplot_kw={"projection": "3d"})

axes[0].plot_surface(V, T, Z_fin, cmap="Blues")
axes[0].set_title("Fin Torque (Nm)")
axes[0].set_xlabel("Velocity (m/s)")
axes[0].set_ylabel("Theta (deg)")
axes[0].set_zlabel("Torque (Nm)")

axes[1].plot_surface(V, T, Z_side, cmap="Reds")
axes[1].set_title("Side Torque (Nm)")
axes[1].set_xlabel("Velocity (m/s)")
axes[1].set_ylabel("Theta (deg)")
axes[1].set_zlabel("Torque (Nm)")

plt.suptitle("MOO-1 | Fin Torque vs Side Torque", fontsize=14)
plt.tight_layout()
plt.show()
