# orbitlab

A structured Python computational orbital mechanics laboratory.

Built by the Computational Science Division, Physical and Life Sciences Department, **NASRDA**.

Follows the *Computational Orbital Mechanics* curriculum — from first simulations to a
full implementation of NASA Technical Note D-233 (Skopinski & Katherine G. Johnson, 1960).

---

## Progress

| Stage | Topic | Status |
|-------|-------|--------|
| 1 | Fix the Foundations — leapfrog, class refactor, tests | ✅ Complete |
| 2 | Extend the Physics — N-body, RK4, energy monitoring | 🔲 |
| 3 | Computational Tools — units, coordinates, orbital elements | 🔲 |
| 4 | The Katherine Johnson Paper (NASA TN D-233) | 🔲 |
| 5 | Professional Tools — REBOUND, chaos, galaxies | 🔲 |

---

## Structure

```
orbitlab/
├── core/
│   ├── constants.py        Physical constants (SI units)
│   └── two_body.py         TwoBodySystem class + sun_jupiter() factory
├── simulations/
│   └── sun_jupiter.py      Animated Sun-Jupiter simulation
├── tests/
│   └── test_stage1.py      Pytest: energy & angular momentum conservation
├── requirements.txt
└── README.md
```

---

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run the animation
python simulations/sun_jupiter.py

# Run the test suite
pytest tests/ -v
```

---

## Stage 1 — What Was Built

- **Leapfrog (Störmer–Verlet) integrator** replacing Euler.
  Euler adds energy every step — orbits spiral outward over long runs.
  Leapfrog is *symplectic*: energy oscillates around the true value but never drifts.

- **`TwoBodySystem` class** (`core/two_body.py`) holding all simulation state:
  no global variables. Public interface: `step()`, `total_energy()`, `angular_momentum()`.

- **`sun_jupiter()` factory function** — initialises Sun-Jupiter at periapsis
  in the barycentre frame using the vis-viva equation.

- **Pytest suite** (`tests/test_stage1.py`) — energy and angular momentum
  conservation both verified to better than 1 part in 10⁶ over 10,000 steps.

- **Animated simulation** (`simulations/sun_jupiter.py`) — live orbital view
  with energy and angular momentum tracking panels.

---

## Running the Tests

```
pytest tests/test_stage1.py -v
```

Expected output:
```
tests/test_stage1.py::test_energy_conservation        PASSED
tests/test_stage1.py::test_angular_momentum_conservation PASSED
```

---

## Dependencies

- Python ≥ 3.9
- numpy
- matplotlib
- pytest
