# core/two_body.py
# Stage 1 deliverable: TwoBodySystem class using leapfrog integration.
#
# Curriculum requirements (Reading Guide, Stage 1):
#   - Leapfrog (Störmer–Verlet) integrator — symplectic, energy-bounded
#   - Class holds all state: no global variables
#   - Exposes step(), total_energy(), angular_momentum()
#   - Nothing else added until Stage 2 tests pass

import numpy as np
from .constants import G


class TwoBodySystem:
    """
    Two-body gravitational system integrated with the leapfrog (Störmer–Verlet)
    method.

    The leapfrog integrator is symplectic: total energy oscillates around its
    true value but never drifts — unlike Euler, which adds energy every step
    and causes orbits to spiral outward.

    Parameters
    ----------
    m1, m2 : float
        Masses of body 1 and body 2 [kg].
    pos1, pos2 : array_like, shape (2,)
        Initial positions of body 1 and body 2 in the barycentre frame [m].
    vel1, vel2 : array_like, shape (2,)
        Initial velocities of body 1 and body 2 in the barycentre frame [m/s].
    dt : float
        Timestep [s].
    """

    def __init__(self, m1, m2, pos1, vel1, pos2, vel2, dt):
        self.mass = np.array([m1, m2], dtype=float)
        self.pos  = np.array([pos1, pos2], dtype=float)   # shape (2, 2)
        self.vel  = np.array([vel1, vel2], dtype=float)   # shape (2, 2)
        self.dt   = float(dt)

    # ── Private helper ────────────────────────────────────────────────────────

    def _acceleration(self, pos):
        """
        Compute gravitational acceleration on each body given positions.

        Uses Newton's third law: force on body i due to body j is equal and
        opposite to force on body j due to body i, so each pair is computed
        once and applied to both bodies with opposite signs.

        Returns
        -------
        acc : ndarray, shape (2, 2)
            Acceleration vectors [m/s²].
        """
        acc = np.zeros_like(pos)
        r_vec = pos[1] - pos[0]          # vector from body 0 → body 1
        r     = np.linalg.norm(r_vec)
        f     = G * self.mass[0] * self.mass[1] / r**2
        f_vec = f * r_vec / r            # force on body 1 (toward body 0 is wrong sign)
        acc[0] =  f_vec / self.mass[0]  # body 0 accelerates toward body 1
        acc[1] = -f_vec / self.mass[1]  # body 1 accelerates toward body 0
        return acc

    # ── Public interface (Stage 1 requirements) ────────────────────────────────

    def step(self):
        """
        Advance the system by one timestep using leapfrog integration.

        Algorithm: half-kick → full drift → half-kick
            v(t + dt/2) = v(t)      + a(r(t))       * dt/2
            r(t + dt)   = r(t)      + v(t + dt/2)   * dt
            v(t + dt)   = v(t+dt/2) + a(r(t + dt))  * dt/2
        """
        dt = self.dt

        # Half-kick: update velocity by half a timestep using current force
        acc = self._acceleration(self.pos)
        self.vel += acc * (dt / 2)

        # Full drift: update position using the half-kicked velocity
        self.pos += self.vel * dt

        # Half-kick: update velocity again using force at the new position
        acc = self._acceleration(self.pos)
        self.vel += acc * (dt / 2)

    def total_energy(self):
        """
        Compute total mechanical energy of the system: kinetic + potential.

        E = (1/2) m1 |v1|² + (1/2) m2 |v2|² - G m1 m2 / |r1 - r2|

        Returns
        -------
        float : total energy [J]. Negative means bound orbit.
        """
        ke = 0.5 * np.sum(self.mass[:, None] * self.vel**2)  # kinetic
        r  = np.linalg.norm(self.pos[1] - self.pos[0])
        pe = -G * self.mass[0] * self.mass[1] / r            # potential
        return ke + pe

    def angular_momentum(self):
        """
        Compute the total z-component of angular momentum: L = Σ mᵢ (rᵢ × vᵢ).

        For a 2D system the cross product has only a z-component.

        Returns
        -------
        float : angular momentum [kg m² s⁻¹]. Conserved for isolated systems.
        """
        L = 0.0
        for i in range(2):
            x, y   = self.pos[i]
            vx, vy = self.vel[i]
            L += self.mass[i] * (x * vy - y * vx)
        return L


# ── Factory function ──────────────────────────────────────────────────────────

def sun_jupiter(dt, e=0.0489, true_anomaly=0.0):
    """
    Construct a TwoBodySystem initialised with Sun-Jupiter parameters.

    Initial conditions are placed in the barycentre frame using the
    ellipse equation and vis-viva speed at the given true anomaly.

    Parameters
    ----------
    dt : float
        Timestep [s].
    e : float
        Orbital eccentricity (Jupiter real value = 0.0489).
    true_anomaly : float
        Starting orbital angle [rad]. 0 = periapsis.

    Returns
    -------
    TwoBodySystem
    """
    from .constants import M_SUN, M_JUP, AU

    M_tot = M_SUN + M_JUP
    mu    = G * M_tot
    a     = 5.2044 * AU                      # Jupiter's semi-major axis

    # Relative separation at given true anomaly (ellipse equation)
    r_rel = a * (1 - e**2) / (1 + e * np.cos(true_anomaly))

    # Relative position vector
    r_vec = r_rel * np.array([np.cos(true_anomaly), np.sin(true_anomaly)])

    # Relative speed from vis-viva equation at periapsis (true_anomaly = 0)
    # General vis-viva: v² = mu*(2/r - 1/a)
    v_rel_mag = np.sqrt(mu * (2 / r_rel - 1 / a))

    # Velocity perpendicular to position vector (tangential, prograde)
    v_vec = v_rel_mag * np.array([-np.sin(true_anomaly), np.cos(true_anomaly)])

    # Fractional masses for barycentre split
    mu_sun = M_SUN / M_tot
    mu_jup = M_JUP / M_tot

    pos1 = -mu_jup * r_vec   # Sun (opposite to Jupiter, scaled by mass fraction)
    pos2 =  mu_sun * r_vec   # Jupiter
    vel1 = -mu_jup * v_vec
    vel2 =  mu_sun * v_vec

    return TwoBodySystem(
        m1=M_SUN, m2=M_JUP,
        pos1=pos1, vel1=vel1,
        pos2=pos2, vel2=vel2,
        dt=dt
    )
