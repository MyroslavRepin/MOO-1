import json
import math
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

# Constants
ROCKET_LENGTH = 0.839  # m — total rocket length
CG = 0.508  # m — center of gravity from nose
CP = 0.607  # m — center of pressure from nose
CNa = 7.429  # — normal force coefficient slope (from OpenRocket)
d = 0.331  # m — moment arm: CG to engine nozzle
l = 0.257  # m — moment arm: CG to control fin CP
F = 105  # Ns — total motor impulse
p = 1.225  # kg/m³ — air density
a = 0.0056  # m² — fin area
theta = 10  # deg — rocket tilt angle from vertical
delta_deg = 10  # deg — fin deflection angle


def CL(delta_deg):
    """
    Lift coefficient of the fin at a given deflection angle.
    Higher delta = more aggressive deflection = higher CL = more force.
    Formula: CL = CNα × δ_rad
    """
    return CNa * math.radians(delta_deg)


def F_fin(p, v, CL, a):
    """
    Aerodynamic force produced by the fins at a given velocity.
    Grows with v² — at double the speed, force is 4x larger.
    Formula: F_fin = 0.5 × ρ × v² × CL × A
    """
    return 0.5 * p * v**2 * CL * a


def F_side(F, theta):
    """
    Horizontal destabilizing force from the motor when rocket is tilted.
    The more the rocket tilts (theta), the larger this force.
    Formula: F_side = F × sin(θ)
    """
    return F * math.sin(math.radians(theta))


def t_side(F, theta, d):
    """
    Torque that tries to tip the rocket over.
    Created by F_side acting at distance d from CG (engine nozzle).
    Formula: τ_side = F_side × d
    """
    return F_side(F, theta) * d


def t_fin(p, v, delta_deg, a, l):
    """
    Corrective torque produced by the fins.
    Must exceed t_side to bring the rocket back to vertical.
    Formula: τ_fin = F_fin × l
    """
    return F_fin(p, v, CL(delta_deg), a) * l


def F_req(F_side, d, l):
    """
    Minimum fin force required to balance the destabilizing torque.
    Derived from: τ_fin = τ_side → F_fin × l = F_side × d
    Formula: F_req = (F_side × d) / l
    """
    return (F_side * d) / l


def delta_balanced(v, theta, F):
    """
    Fin deflection angle (degrees) needed to produce 1.3 × F_req.
    This is the feedforward output — tells the servo exactly where to go.
    30% margin ensures fins always overpower the destabilizing force.
    Formula: δ = 1.3 × (F_side × d) / (l × 0.5 × ρ × v² × A × CNα)
    """
    f_side = F_side(F, theta)
    delta_rad = (1.3 * f_side * d) / (l * 0.5 * p * v**2 * a * CNa)
    return math.degrees(delta_rad)


def simulate(velocity, theta, F, balance_delta=True, delta: Optional[float] = None):
    """
    Runs one simulation step for given velocity, tilt angle, and motor force.
    Computes all forces and torques, then prints a summary.
    fin_force should always be ~1.3 × f_req if delta_balanced works correctly.
    """
    if balance_delta:
        delta_deg = delta_balanced(velocity, theta, F)
    else:
        if delta is None:
            raise ValueError("delta must be provided when balance_delta=False")
        delta_deg = delta

    side_torque = t_side(F, theta, d)
    fin_torque = t_fin(p, velocity, delta_deg, a, l)
    side_force = F_side(F, theta)
    fin_force = F_fin(p, velocity, CL(delta_deg), a)
    f_req_val = F_req(side_force, d, l)

    data = {
        "velocity": velocity,
        "delta_deg": delta_deg,
        "theta": theta,
        "side_torque": side_torque,
        "fin_torque": fin_torque,
        "f_req": f_req_val,
        "fin_force": fin_force,
        "side_force": side_force,
    }
    # print(json.dumps(data, indent=2))
    return data


velocities = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150]
fin_forces = []
fin_reqs = []

for velocity in velocities:
    result = simulate(velocity=velocity, theta=7, F=F, balance_delta=False, delta=15)
    fin_forces.append(result["fin_force"])
    fin_reqs.append(result["f_req"])

print(fin_forces)

plt.plot(velocities, fin_forces)
plt.axhline(y=11.786, color="red", linestyle="--", label="F_req")
plt.xlabel("Velocity (m/s)")
plt.ylabel("F_fin (N)")
plt.title("F_fin vs Velocity")
plt.grid(True)
plt.show()
# simulate(velocity=150, theta=7, F=F)
