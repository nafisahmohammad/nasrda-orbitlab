# simulations/euler_vs_leapfrog.py
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from core.two_body import sun_jupiter
from core.constants import DAY, YEAR, G

JUPITER_PERIOD  = 11.86 * YEAR
N_ORBITS        = 100
DT              = DAY
TOTAL_STEPS     = int(N_ORBITS * JUPITER_PERIOD / DT)
SAMPLE_EVERY    = 50

print(f"Simulating {N_ORBITS} Jupiter orbits = {N_ORBITS * 11.86:.0f} years")
print(f"Total steps : {TOTAL_STEPS:,}")

def euler_step(pos, vel, mass, dt):
    acc = np.zeros_like(pos)
    r_vec = pos[1] - pos[0]
    r     = np.linalg.norm(r_vec)
    f_hat = r_vec / r
    acc[0] =  G * mass[1] / r**2 * f_hat
    acc[1] = -G * mass[0] / r**2 * f_hat
    vel = vel + acc * dt
    pos = pos + vel * dt
    return pos, vel

def total_energy(pos, vel, mass):
    ke = 0.5 * np.sum(mass[:, None] * vel**2)
    r  = np.linalg.norm(pos[1] - pos[0])
    pe = -G * mass[0] * mass[1] / r
    return ke + pe

print("Running Euler...")
sys_e = sun_jupiter(dt=DT)
pos_e = sys_e.pos.copy()
vel_e = sys_e.vel.copy()
mass  = sys_e.mass.copy()
E0_euler = total_energy(pos_e, vel_e, mass)
t_euler, dE_euler = [], []
for step in range(TOTAL_STEPS):
    if step % SAMPLE_EVERY == 0:
        E = total_energy(pos_e, vel_e, mass)
        t_euler.append(step * DT / YEAR)
        dE_euler.append((E - E0_euler) / abs(E0_euler))
    pos_e, vel_e = euler_step(pos_e, vel_e, mass, DT)
print(f"  Done. Final dE/E0 = {dE_euler[-1]:.4e}")

print("Running Leapfrog...")
sys_l = sun_jupiter(dt=DT)
E0_leapfrog = sys_l.total_energy()
t_leap, dE_leap = [], []
for step in range(TOTAL_STEPS):
    if step % SAMPLE_EVERY == 0:
        E = sys_l.total_energy()
        t_leap.append(step * DT / YEAR)
        dE_leap.append((E - E0_leapfrog) / abs(E0_leapfrog))
    sys_l.step()
print(f"  Done. Final dE/E0 = {dE_leap[-1]:.4e}")

fig = plt.figure(figsize=(14, 9), facecolor="#0d0d1a")
fig.suptitle("Euler vs Leapfrog — Total Energy over 100 Jupiter Orbits (~1,186 years)\nSun-Jupiter System  |  dt = 1 day  |  NASRDA Computational Orbital Mechanics", color="white", fontsize=12, fontweight="bold", y=0.98)

gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)
ax_euler = fig.add_subplot(gs[0, 0])
ax_leap  = fig.add_subplot(gs[0, 1])
ax_comp  = fig.add_subplot(gs[1, :])

for ax in [ax_euler, ax_leap, ax_comp]:
    ax.set_facecolor("#0d0d1a")
    for spine in ax.spines.values():
        spine.set_color("#444466")
    ax.tick_params(colors="#aaaacc", labelsize=9)
    ax.xaxis.label.set_color("#aaaacc")
    ax.yaxis.label.set_color("#aaaacc")
    ax.title.set_color("white")
    ax.grid(color="#1a1a3a", linewidth=0.6)
    ax.axhline(0, color="#555577", linewidth=0.8, linestyle="--")

ax_euler.plot(t_euler, dE_euler, color="#ff4444", linewidth=0.8)
ax_euler.set_title("Euler Integration", fontsize=11, color="#ff8888")
ax_euler.set_xlabel("Time [years]")
ax_euler.set_ylabel("ΔE / E₀")
ax_euler.text(0.03, 0.92, "Energy climbs monotonically.\nOrbit slowly spirals outward.", transform=ax_euler.transAxes, color="#ff8888", fontsize=8, va="top", bbox=dict(boxstyle="round,pad=0.3", facecolor="#1a0000", edgecolor="#ff4444", alpha=0.8))

ax_leap.plot(t_leap, dE_leap, color="#00aaff", linewidth=0.8)
ax_leap.set_title("Leapfrog (Störmer–Verlet)", fontsize=11, color="#88ccff")
ax_leap.set_xlabel("Time [years]")
ax_leap.set_ylabel("ΔE / E₀")
ax_leap.text(0.03, 0.92, "Energy oscillates — no drift.\nOrbit remains stable for millennia.", transform=ax_leap.transAxes, color="#88ccff", fontsize=8, va="top", bbox=dict(boxstyle="round,pad=0.3", facecolor="#00001a", edgecolor="#0088ff", alpha=0.8))

ax_comp.plot(t_euler, dE_euler, color="#ff4444", linewidth=0.9, label="Euler")
ax_comp.plot(t_leap,  dE_leap,  color="#00aaff", linewidth=0.9, label="Leapfrog")
ax_comp.set_title("Direct Comparison", fontsize=11, color="white")
ax_comp.set_xlabel("Time [years]")
ax_comp.set_ylabel("ΔE / E₀")
ax_comp.legend(fontsize=10, facecolor="#1a1a2e", edgecolor="#444466", labelcolor="white", loc="upper left")

plt.tight_layout(rect=[0, 0, 1, 0.95])
plt.savefig(os.path.join(os.path.dirname(__file__), "..", "euler_vs_leapfrog.png"), dpi=150, bbox_inches="tight", facecolor="#0d0d1a")
print("Plot saved → euler_vs_leapfrog.png")
plt.show()