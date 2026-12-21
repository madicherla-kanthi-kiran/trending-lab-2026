"""Quantum-classical hybrid benchmark on a small statevector simulator.

Implements exact statevector evolution for a few qubits (H, Ry, CNOT),
seeded measurement sampling, and a variational (VQE-style) search that
minimises a 2-qubit Ising cost with a classical coordinate-descent loop,
compared against brute-force classical enumeration. This is a teaching
simulator: state size doubles per qubit and nothing here runs on
quantum hardware or shows quantum advantage.
"""
from __future__ import annotations

import cmath
import itertools
import math
import random
import time
from dataclasses import dataclass

State = list[complex]


def zero_state(n_qubits: int) -> State:
    if not 1 <= n_qubits <= 10:
        raise ValueError("simulator supports 1..10 qubits (state doubles each qubit)")
    state = [0j] * (2 ** n_qubits)
    state[0] = 1 + 0j
    return state


def _apply_single(state: State, n: int, qubit: int,
                  m00: complex, m01: complex, m10: complex, m11: complex) -> State:
    out = list(state)
    step = 1 << qubit
    for base in range(0, len(state), step * 2):
        for offset in range(step):
            i0, i1 = base + offset, base + offset + step
            a, b = state[i0], state[i1]
            out[i0] = m00 * a + m01 * b
            out[i1] = m10 * a + m11 * b
    return out


def hadamard(state: State, n: int, qubit: int) -> State:
    s = 1 / math.sqrt(2)
    return _apply_single(state, n, qubit, s, s, s, -s)


def ry(state: State, n: int, qubit: int, theta: float) -> State:
    c, s = math.cos(theta / 2), math.sin(theta / 2)
    return _apply_single(state, n, qubit, c, -s, s, c)


def cnot(state: State, n: int, control: int, target: int) -> State:
    out = [0j] * len(state)
    for i, amplitude in enumerate(state):
        j = i ^ (1 << target) if (i >> control) & 1 else i
        out[j] = amplitude
    return out


def probabilities(state: State) -> list[float]:
    return [round(abs(a) ** 2, 12) for a in state]


def sample(state: State, shots: int, seed: int = 0) -> dict[str, int]:
    if shots < 1:
        raise ValueError("shots must be >= 1")
    rng = random.Random(seed)
    probs = probabilities(state)
    n = int(math.log2(len(state)))
    counts: dict[str, int] = {}
    for _ in range(shots):
        draw, cumulative, chosen = rng.random(), 0.0, len(probs) - 1
        for i, p in enumerate(probs):
            cumulative += p
            if draw < cumulative:
                chosen = i
                break
        label = format(chosen, f"0{n}b")
        counts[label] = counts.get(label, 0) + 1
    return dict(sorted(counts.items()))


def bell_state() -> State:
    state = hadamard(zero_state(2), 2, 0)
    return cnot(state, 2, control=0, target=1)


# --- Variational hybrid optimisation --------------------------------------
# Cost: minimise E = -(z0 + z1) + 0.5 * z0*z1 over bits, z in {+1,-1}
# (bit 0 -> z=+1). The code reports whatever enumeration finds;
# it does not hard-code the ground state.

def _z(bit: int) -> float:
    return 1.0 if bit == 0 else -1.0


def ising_cost(bits: tuple[int, ...]) -> float:
    return -(_z(bits[0]) + _z(bits[1])) + 0.5 * _z(bits[0]) * _z(bits[1])


def brute_force() -> tuple[tuple[int, ...], float]:
    candidates = [(bits, ising_cost(bits)) for bits in itertools.product((0, 1), repeat=2)]
    return min(candidates, key=lambda item: item[1])


def ansatz_expectation(thetas: tuple[float, float]) -> float:
    """Exact expectation of the cost under Ry(theta) on each qubit."""
    state = zero_state(2)
    state = ry(state, 2, 0, thetas[0])
    state = ry(state, 2, 1, thetas[1])
    total = 0.0
    for i, p in enumerate(probabilities(state)):
        bits = ((i >> 0) & 1, (i >> 1) & 1)
        total += p * ising_cost(bits)
    return total


@dataclass
class HybridResult:
    thetas: tuple[float, float]
    expectation: float
    best_bits: tuple[int, ...]
    brute_bits: tuple[int, ...]
    brute_cost: float
    iterations: int
    elapsed_ms: float
    matched_brute_force: bool


def variational_search(step: float = 0.4, rounds: int = 60) -> HybridResult:
    """Classical coordinate descent over circuit parameters (hybrid loop)."""
    start = time.perf_counter()
    thetas = [0.3, -0.2]
    best = ansatz_expectation((thetas[0], thetas[1]))
    iterations = 0
    current_step = step
    for _ in range(rounds):
        improved = False
        for idx in range(2):
            for direction in (current_step, -current_step):
                trial = list(thetas)
                trial[idx] += direction
                value = ansatz_expectation((trial[0], trial[1]))
                iterations += 1
                if value < best - 1e-12:
                    thetas, best, improved = trial, value, True
        if not improved:
            current_step /= 2
            if current_step < 1e-4:
                break
    # Most probable bitstring under the optimised circuit.
    state = ry(ry(zero_state(2), 2, 0, thetas[0]), 2, 1, thetas[1])
    probs = probabilities(state)
    best_index = max(range(len(probs)), key=lambda i: probs[i])
    best_bits = ((best_index >> 0) & 1, (best_index >> 1) & 1)
    brute_bits, brute_cost = brute_force()
    return HybridResult(
        thetas=(round(thetas[0], 6), round(thetas[1], 6)),
        expectation=round(best, 6), best_bits=best_bits,
        brute_bits=brute_bits, brute_cost=brute_cost, iterations=iterations,
        elapsed_ms=round((time.perf_counter() - start) * 1000, 4),
        matched_brute_force=best_bits == brute_bits)
