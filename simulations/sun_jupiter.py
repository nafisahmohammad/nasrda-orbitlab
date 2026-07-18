# simulations/sun_jupiter.py
# Sun-Jupiter orbital animation using the TwoBodySystem class.
#
# Shows:
#   - Live orbital animation (top panel)
#   - Total energy vs time (bottom-left) — flat = healthy leapfrog
#   - Angular momentum vs time (bottom-right) — should be constant
#
# Run directly: python simulations/sun_jupiter.py

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from core.two_body import sun_jupiter
from core.constants import DAY, YEAR, AU, G, M_SUN, M_JUP

# ── Simulation parameters ─────────────────────────────────────────────────────
DT          = DAY

# Calculate orbital period from Kepler's Third Law: T = 2π √(a³/μ)
a       = 5.2044 * AU                        # Jupiter's semi-major axis
mu      = G * (M_SUN + M_JUP)               # standard gravitational parameter
T_orbit = 2 * np.pi * np.sqrt(a**3 / mu)    # orbital period in seconds
T_years = T_orbit / YEAR                     # convert to years

print(f"Computed orbital period : {T_years:.4f} years")
print(f"                        = {T_orbit/DAY:.1f} days")
print(f"Animation will stop after one complete orbit.")

STEPS_TOTAL     = int(T_orbit / DAY)        # exact number of days per orbit
STEPS_PER_FRAME = 50
# ── Initialise system ─────────────────────────────────────────────────────────
sys_obj = sun_jupiter(dt=DT)
E0 = sys_obj.total_energy()
L0 = sys_obj.angular_momentum()

# ── History buffers ───────────────────────────────────────────────────────────
MAX_TRAIL = 2000             # number of positions kept for orbit trail

sun_trail_x, sun_trail_y   = [], []
jup_trail_x, jup_trail_y   = [], []
time_arr, energy_arr, lmom_arr = [], [], []
step_count = [0]

# ── Figure layout ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(13, 8), facecolor="#0d0d1a")
fig.suptitle("Sun-Jupiter System — Leapfrog Integration",
             color="white", fontsize=13, fontweight="bold")

gs = fig.add_gridspec(2, 2, width_ratios=[2, 1], hspace=0.4, wspace=0.35)

ax_orb = fig.add_subplot(gs[:, 0])   # orbital view spans both rows
ax_e   = fig.add_subplot(gs[0, 1])   # energy panel
ax_l   = fig.add_subplot(gs[1, 1])   # angular momentum panel

for ax in [ax_orb, ax_e, ax_l]:
    ax.set_facecolor("#0d0d1a")
    for spine in ax.spines.values():
        spine.set_color("#444466")
    ax.tick_params(colors="#aaaacc", labelsize=8)
    ax.xaxis.label.set_color("#aaaacc")
    ax.yaxis.label.set_color("#aaaacc")
    ax.title.set_color("white")

# Orbital panel
ax_orb.set_xlim(-6.5, 6.5)
ax_orb.set_ylim(-6.5, 6.5)
ax_orb.set_aspect("equal")
ax_orb.set_xlabel("x [AU]")
ax_orb.set_ylabel("y [AU]")
ax_orb.set_title("Orbital View")
ax_orb.grid(color="#222244", linewidth=0.5)

# Energy panel
ax_e.set_title("Total Energy", fontsize=9)
ax_e.set_xlabel("Time [yr]", fontsize=8)
ax_e.set_ylabel("ΔE / E₀", fontsize=8)
ax_e.grid(color="#222244", linewidth=0.5)
ax_e.axhline(0, color="#444466", linewidth=0.8)

# Angular momentum panel
ax_l.set_title("Angular Momentum", fontsize=9)
ax_l.set_xlabel("Time [yr]", fontsize=8)
ax_l.set_ylabel("ΔL / L₀", fontsize=8)
ax_l.grid(color="#222244", linewidth=0.5)
ax_l.axhline(0, color="#444466", linewidth=0.8)

# ── Plot elements (updated each frame) ───────────────────────────────────────
sun_dot,  = ax_orb.plot([], [], "o", color="#FFD700", markersize=14, zorder=5, label="Sun")
jup_dot,  = ax_orb.plot([], [], "o", color="#C2884A", markersize=7,  zorder=5, label="Jupiter")
sun_line, = ax_orb.plot([], [], "-", color="#FFD70044", linewidth=0.7)
jup_line, = ax_orb.plot([], [], "-", color="#C2884A66", linewidth=0.7)
bary_dot, = ax_orb.plot([0], [0], "+", color="white", markersize=8, zorder=6, label="Barycentre")
time_txt  = ax_orb.text(0.02, 0.96, "", transform=ax_orb.transAxes,
                         color="white", fontsize=9, va="top")
ax_orb.legend(loc="lower right", fontsize=8,
              facecolor="#1a1a2e", edgecolor="#444466", labelcolor="white")

energy_line, = ax_e.plot([], [], color="#00aaff", linewidth=0.9)
lmom_line,   = ax_l.plot([], [], color="#00ffaa", linewidth=0.9)


# ── Animation callbacks ───────────────────────────────────────────────────────

def init():
    sun_dot.set_data([], [])
    jup_dot.set_data([], [])
    sun_line.set_data([], [])
    jup_line.set_data([], [])
    energy_line.set_data([], [])
    lmom_line.set_data([], [])
    return sun_dot, jup_dot, sun_line, jup_line, energy_line, lmom_line, time_txt


def update(frame):
    # Advance simulation
    for _ in range(STEPS_PER_FRAME):
        sys_obj.step()
        step_count[0] += 1

    # Record positions (convert to AU)
    sx, sy = sys_obj.pos[0] / AU
    jx, jy = sys_obj.pos[1] / AU

    sun_trail_x.append(sx);  sun_trail_y.append(sy)
    jup_trail_x.append(jx);  jup_trail_y.append(jy)
    if len(sun_trail_x) > MAX_TRAIL:
        sun_trail_x.pop(0); sun_trail_y.pop(0)
        jup_trail_x.pop(0); jup_trail_y.pop(0)

    # Record energy and momentum
    t_yr = step_count[0] * DT / YEAR
    dE   = (sys_obj.total_energy()      - E0) / abs(E0)
    dL   = (sys_obj.angular_momentum()  - L0) / abs(L0)
    time_arr.append(t_yr)
    energy_arr.append(dE)
    lmom_arr.append(dL)

    # Update orbital dots and trails
    sun_dot.set_data([sx], [sy])
    jup_dot.set_data([jx], [jy])
    sun_line.set_data(sun_trail_x, sun_trail_y)
    jup_line.set_data(jup_trail_x, jup_trail_y)
    time_txt.set_text(f"t = {t_yr:.1f} yr")

    # Update energy plot
    energy_line.set_data(time_arr, energy_arr)
    ax_e.relim(); ax_e.autoscale_view()

    # Update angular momentum plot
    lmom_line.set_data(time_arr, lmom_arr)
    ax_l.relim(); ax_l.autoscale_view()

    return sun_dot, jup_dot, sun_line, jup_line, energy_line, lmom_line, time_txt


# ── Run ───────────────────────────────────────────────────────────────────────
frames = STEPS_TOTAL // STEPS_PER_FRAME
ani = animation.FuncAnimation(
    fig, update, frames=frames,
    init_func=init, interval=20, blit=False, repeat=False
)

plt.show()
