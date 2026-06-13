# tests/test_stage1.py
# Stage 1 pytest suite — curriculum requirement:
#   "Two passing pytest tests: energy conservation and angular momentum
#    conservation over 10,000 steps."
#
# A correct leapfrog implementation should pass both tests at tolerance 1e-6.
# An Euler implementation would fail at the same tolerance for long runs.

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from core.two_body import sun_jupiter
from core.constants import DAY


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def system():
    """Fresh Sun-Jupiter system at periapsis, dt = 1 day."""
    return sun_jupiter(dt=DAY)


# ── Tests ─────────────────────────────────────────────────────────────────────

def test_energy_conservation(system):
    """
    Total mechanical energy must be conserved to within 1 part in 10^6
    over 10,000 leapfrog steps.

    Leapfrog is symplectic: energy oscillates slightly but never drifts.
    This test would fail for an Euler integrator, which adds energy every step.
    """
    E0 = system.total_energy()

    for _ in range(10_000):
        system.step()

    E1 = system.total_energy()
    relative_error = abs(E1 - E0) / abs(E0)

    assert relative_error < 1e-6, (
        f"Energy drifted by {relative_error:.2e} "
        f"(E0={E0:.6e} J, E1={E1:.6e} J). "
        f"Leapfrog should hold this below 1e-6."
    )


def test_angular_momentum_conservation(system):
    """
    Total angular momentum must be conserved to within 1 part in 10^6
    over 10,000 leapfrog steps.

    Angular momentum is an exact invariant for any isolated two-body system
    with a central force. Numerical error should be near machine precision.
    """
    L0 = system.angular_momentum()

    for _ in range(10_000):
        system.step()

    L1 = system.angular_momentum()
    relative_error = abs(L1 - L0) / abs(L0)

    assert relative_error < 1e-6, (
        f"Angular momentum drifted by {relative_error:.2e} "
        f"(L0={L0:.6e}, L1={L1:.6e}). "
        f"This should be conserved to near machine precision."
    )
