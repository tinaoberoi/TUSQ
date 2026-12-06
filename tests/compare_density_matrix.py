#!/usr/bin/env python3
"""
Compare the tusq CLI with an exact density matrix simulation in numpy.

For each test circuit, this script:
  1. Writes the circuit to a temporary QASM file.
  2. Calculates the exact output distribution with a density matrix.
     It applies the same noise as the tusq QASM loader (-d and -b).
  3. Runs tusq on the file and reads the counts (--json).
  4. Does a chi-square goodness of fit test of the counts against the exact distribution.

A circuit fails if the p-value is less than --alpha, or if tusq gives a bitstring with exact probability 0.

Usage
─────
    python3 tests/compare_density_matrix.py [--tusq build/tusq] [--shots 100000] [--alpha 1e-3]

Conventions (the same as tusq)
──────────────────────────────
- Qubit 0 is the least significant bit of the statevector index.
- tusq prints bitstrings with the highest qubit first.
- Rx(θ) = exp(-iθX/2), Ry(θ) = exp(-iθY/2), Rz(θ) = exp(-iθZ/2), Rzz(θ) = exp(-iθZZ/2).
- u1(λ) = Rz(λ). u2(φ, λ) = Rz(φ) Ry(π/2) Rz(λ). u3(θ, φ, λ) = Rz(φ) Ry(θ) Rz(λ). These are correct up to a global phase.
- -d adds depolarizing noise after each gate except amp_damp. Gates with 1 target qubit get
  (1-p)ρ + p/3 (XρX + YρY + ZρZ) on the target. cx has 1 target, so its control gets no noise.
  rzz has 2 targets and gets p/15 for each of the 15 non identity Pauli pairs.
- -b adds a bit flip, (1-p)ρ + p XρX, on each qubit at the end of the circuit.
- amp_damp(γ) has the Kraus operators K0 = [[1, 0], [0, sqrt(1-γ)]] and K1 = [[0, sqrt(γ)], [0, 0]].
"""

import argparse
import itertools
import json
import math
import os
import re
import subprocess
import sys
import tempfile

import numpy as np
from scipy import stats

# ── Single qubit matrices ────────────────────────────────────────────────────
I2 = np.eye(2, dtype=complex)
X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.array([[1, 0], [0, -1]], dtype=complex)
H = np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)
SX = 0.5 * np.array([[1 + 1j, 1 - 1j], [1 - 1j, 1 + 1j]], dtype=complex)
PAULIS = [I2, X, Y, Z]


def rx(theta):
    return math.cos(theta / 2) * I2 - 1j * math.sin(theta / 2) * X


def ry(theta):
    return math.cos(theta / 2) * I2 - 1j * math.sin(theta / 2) * Y


def rz(theta):
    return np.diag([np.exp(-1j * theta / 2), np.exp(1j * theta / 2)])


def rzz(theta):
    return np.diag([np.exp(-1j * theta / 2), np.exp(1j * theta / 2),
                    np.exp(1j * theta / 2), np.exp(-1j * theta / 2)])


# cx in the local order (target, control): the control is bit 1 of the local index
CX_TARGET_CONTROL = np.array([[1, 0, 0, 0],
                              [0, 1, 0, 0],
                              [0, 0, 0, 1],
                              [0, 0, 1, 0]], dtype=complex)


def embed(op, qubits, n_qubits):
    """
    Make the full 2^n x 2^n matrix of an operator on some qubits.
    qubits[k] is the qubit of bit k of the local index of op.
    """
    dim = 2 ** n_qubits
    m = len(qubits)
    full = np.zeros((dim, dim), dtype=complex)
    for col in range(dim):
        local_col = sum(((col >> q) & 1) << k for k, q in enumerate(qubits))
        rest = col
        for q in qubits:
            rest &= ~(1 << q)
        for local_row in range(2 ** m):
            amp = op[local_row, local_col]
            if amp == 0:
                continue
            row = rest
            for k, q in enumerate(qubits):
                row |= ((local_row >> k) & 1) << q
            full[row, col] += amp
        # Each column has at most 2^m entries, so this loop is fast for small circuits
    return full


class DensityMatrix:
    """
    A density matrix of n qubits, with the operations that the tusq loader uses.
    """

    def __init__(self, n_qubits):
        self.n = n_qubits
        self.rho = np.zeros((2 ** n_qubits, 2 ** n_qubits), dtype=complex)
        self.rho[0, 0] = 1.0

    def unitary(self, op, qubits):
        u = embed(op, qubits, self.n)
        self.rho = u @ self.rho @ u.conj().T

    def channel(self, kraus_ops, qubits):
        full = [embed(k, qubits, self.n) for k in kraus_ops]
        self.rho = sum(k @ self.rho @ k.conj().T for k in full)

    def depolarizing(self, p, qubit):
        self.channel([math.sqrt(1 - p) * I2] + [math.sqrt(p / 3) * P for P in PAULIS[1:]], [qubit])

    def depolarizing_2qubit(self, p, qubits):
        kraus = []
        for a, b in itertools.product(range(4), repeat=2):
            weight = (1 - p) if (a == 0 and b == 0) else p / 15
            # Bit 0 of the local index is qubits[0], so kron puts qubits[1] first
            kraus.append(math.sqrt(weight) * np.kron(PAULIS[b], PAULIS[a]))
        self.channel(kraus, qubits)

    def bit_flip(self, p, qubit):
        self.channel([math.sqrt(1 - p) * I2, math.sqrt(p) * X], [qubit])

    def amplitude_damping(self, gamma, qubit):
        k0 = np.array([[1, 0], [0, math.sqrt(1 - gamma)]], dtype=complex)
        k1 = np.array([[0, math.sqrt(gamma)], [0, 0]], dtype=complex)
        self.channel([k0, k1], [qubit])

    def probabilities(self):
        p = np.real(np.diag(self.rho)).copy()
        p[p < 0] = 0.0
        return p / p.sum()


# ── QASM ─────────────────────────────────────────────────────────────────────
LINE_RE = re.compile(r"^(\w+)(?:\(([^)]*)\))?\s+(.*);")


def parse_param(text):
    # Only our own test circuits come here. They use numbers and simple pi expressions.
    return float(eval(text, {"__builtins__": {}}, {"pi": math.pi}))


def parse_qubits(text):
    return [int(q) for q in re.findall(r"\[(\d+)\]", text)]


def simulate(qasm, depolarizing, bitflip, p):
    """
    Calculate the exact output distribution of a QASM circuit, with the same noise as the tusq loader.
    Return the number of qubits and the probability of each basis state index.
    """
    n_qubits = None
    dm = None
    for raw_line in qasm.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith(("OPENQASM", "include", "creg", "measure", "barrier")):
            continue
        if line.startswith("qreg"):
            n_qubits = parse_qubits(line)[0]
            dm = DensityMatrix(n_qubits)
            continue

        match = LINE_RE.match(line)
        if match is None:
            raise ValueError(f"Cannot parse line: {line}")
        name, param_text, qubit_text = match.groups()
        params = [parse_param(t) for t in param_text.split(",")] if param_text else []
        qubits = parse_qubits(qubit_text)

        # Each entry is (matrix, local qubit order, target qubits for -d noise)
        if name in ("h", "x", "y", "z", "sx"):
            gates = [({"h": H, "x": X, "y": Y, "z": Z, "sx": SX}[name], qubits, qubits)]
        elif name == "cx":
            control, target = qubits
            gates = [(CX_TARGET_CONTROL, [target, control], [target])]
        elif name in ("rx", "ry", "rz"):
            gates = [({"rx": rx, "ry": ry, "rz": rz}[name](params[0]), qubits, qubits)]
        elif name == "rzz":
            gates = [(rzz(params[0]), qubits, qubits)]
        elif name == "u1":
            gates = [(rz(params[0]), qubits, qubits)]
        elif name == "u2":
            phi, lam = params
            gates = [(rz(lam), qubits, qubits), (ry(math.pi / 2), qubits, qubits), (rz(phi), qubits, qubits)]
        elif name in ("u3", "u"):
            theta, phi, lam = params
            gates = [(rz(lam), qubits, qubits), (ry(theta), qubits, qubits), (rz(phi), qubits, qubits)]
        elif name == "amp_damp":
            # The loader does not add noise after amp_damp
            dm.amplitude_damping(params[0], qubits[0])
            continue
        else:
            raise ValueError(f"Unknown gate: {name}")

        for op, local_qubits, targets in gates:
            dm.unitary(op, local_qubits)
            if depolarizing and len(targets) == 1:
                dm.depolarizing(p, targets[0])
            elif depolarizing and len(targets) == 2:
                dm.depolarizing_2qubit(p, targets)

    if bitflip:
        for q in range(n_qubits):
            dm.bit_flip(p, q)
    return n_qubits, dm.probabilities()


# ── Test circuits ────────────────────────────────────────────────────────────
HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\n'

# Each entry is (name, QASM body, tusq flags, noise probability)
CIRCUITS = [
    ("decay_from_one",
     "qreg q[1];\nx q[0];\namp_damp(0.3) q[0];\n",
     [], 0.0),

    ("coherence",
     "qreg q[1];\nh q[0];\namp_damp(0.36) q[0];\nh q[0];\n",
     [], 0.0),

    # Undo the GHZ state after the damping. The result depends on the coherence of the no decay branch.
    ("ghz3_damp_uncompute",
     "qreg q[3];\nh q[0];\ncx q[0], q[1];\ncx q[1], q[2];\n"
     "amp_damp(0.1) q[0];\namp_damp(0.2) q[1];\namp_damp(0.3) q[2];\n"
     "cx q[1], q[2];\ncx q[0], q[1];\nh q[0];\n",
     [], 0.0),

    # Two damping gates one after the other make an empty segment
    ("repeated_damp_bitflip",
     "qreg q[2];\nx q[0];\nx q[1];\namp_damp(0.3) q[0];\namp_damp(0.5) q[0];\n"
     "amp_damp(0.2) q[1];\nh q[1];\n",
     ["-b"], 0.05),

    ("rotations_depolarizing",
     "qreg q[3];\nrx(pi/3) q[0];\nry(pi/4) q[1];\nrz(pi/6) q[2];\ncx q[0], q[1];\n"
     "amp_damp(0.25) q[1];\ncx q[1], q[2];\nsx q[0];\namp_damp(0.15) q[2];\nh q[2];\n",
     ["-d"], 0.02),

    ("qaoa3_damp",
     "qreg q[3];\nh q[0];\nh q[1];\nh q[2];\nrzz(1.2) q[0], q[1];\nrzz(1.2) q[1], q[2];\n"
     "amp_damp(0.1) q[0];\namp_damp(0.1) q[1];\namp_damp(0.1) q[2];\n"
     "rx(1.6) q[0];\nrx(1.6) q[1];\nrx(1.6) q[2];\n",
     [], 0.0),

    # The same circuit with -d also checks the 2 qubit depolarizing noise after rzz
    ("qaoa3_damp_depolarizing",
     "qreg q[3];\nh q[0];\nh q[1];\nh q[2];\nrzz(1.2) q[0], q[1];\nrzz(1.2) q[1], q[2];\n"
     "amp_damp(0.1) q[0];\namp_damp(0.1) q[1];\namp_damp(0.1) q[2];\n"
     "rx(1.6) q[0];\nrx(1.6) q[1];\nrx(1.6) q[2];\n",
     ["-d"], 0.01),

    ("u_gates_depolarizing",
     "qreg q[2];\nu3(1.1,0.4,-0.7) q[0];\nu2(0.3,1.9) q[1];\nu1(0.8) q[0];\ncx q[0], q[1];\n"
     "amp_damp(0.4) q[0];\nu3(0.5,1.2,0.3) q[0];\ncx q[1], q[0];\namp_damp(0.2) q[1];\n",
     ["-d"], 0.03),

    ("four_qubits_all_noise",
     "qreg q[4];\nh q[0];\nh q[1];\nh q[2];\nh q[3];\ncx q[0], q[1];\ncx q[2], q[3];\n"
     "amp_damp(0.3) q[1];\ncx q[1], q[2];\nry(0.7) q[3];\namp_damp(0.2) q[2];\namp_damp(0.2) q[3];\n"
     "cx q[3], q[0];\nh q[0];\n",
     ["-d", "-b"], 0.02),

    # A circuit without damping checks the comparison itself, on the old code path
    ("no_damp_control",
     "qreg q[3];\nrx(pi/3) q[0];\nry(pi/4) q[1];\nrz(pi/6) q[2];\ncx q[0], q[1];\ncx q[1], q[2];\nh q[2];\n",
     ["-d"], 0.02),
]


def run_tusq(tusq, qasm_path, shots, flags, p):
    cmd = [tusq, qasm_path, "-s", str(shots), "--json"] + flags
    if p > 0:
        cmd += ["-p", str(p)]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=True)
    return json.loads(result.stdout)


def compare(counts, probs, n_qubits, shots):
    """
    Chi-square goodness of fit test. Bins with an expected count below 5 are merged into one bin.
    Return (p-value, total variation distance, list of impossible bitstrings that tusq gave).
    """
    observed = np.zeros(2 ** n_qubits)
    for bitstring, count in counts.items():
        observed[int(bitstring, 2)] = count
    if observed.sum() != shots:
        raise ValueError(f"tusq gave {int(observed.sum())} samples, expected {shots}")

    impossible = [format(i, f"0{n_qubits}b") for i in range(2 ** n_qubits) if probs[i] < 1e-12 and observed[i] > 0]

    expected = probs * shots
    big = expected >= 5
    obs_bins = list(observed[big])
    exp_bins = list(expected[big])
    if (~big).any() and expected[~big].sum() > 0:
        obs_bins.append(observed[~big].sum())
        exp_bins.append(expected[~big].sum())

    if len(obs_bins) < 2:
        p_value = 1.0
    else:
        p_value = stats.chisquare(obs_bins, exp_bins).pvalue
    tvd = 0.5 * np.abs(observed / shots - probs).sum()
    return p_value, tvd, impossible


def main():
    default_tusq = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "tusq")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tusq", default=default_tusq, help="Path to the tusq binary")
    parser.add_argument("--shots", type=int, default=100000, help="Shots for each circuit")
    parser.add_argument("--alpha", type=float, default=1e-3, help="Fail if the p-value is less than this")
    args = parser.parse_args()

    n_failed = 0
    print(f"{'circuit':<26} {'flags':<8} {'p-value':>9} {'TVD':>8}  result")
    for name, body, flags, p in CIRCUITS:
        qasm = HEADER + body
        n_qubits, probs = simulate(qasm, "-d" in flags, "-b" in flags, p)

        with tempfile.NamedTemporaryFile("w", suffix=".qasm", delete=False) as f:
            f.write(qasm)
            qasm_path = f.name
        try:
            counts = run_tusq(args.tusq, qasm_path, args.shots, flags, p)
        finally:
            os.remove(qasm_path)

        p_value, tvd, impossible = compare(counts, probs, n_qubits, args.shots)
        ok = p_value >= args.alpha and not impossible
        n_failed += 0 if ok else 1
        result = "ok" if ok else "FAIL"
        if impossible:
            result += f" (impossible bitstrings: {', '.join(impossible)})"
        print(f"{name:<26} {' '.join(flags):<8} {p_value:>9.3g} {tvd:>8.4f}  {result}")

    print(f"\n{len(CIRCUITS) - n_failed} of {len(CIRCUITS)} circuits match the density matrix result")
    return 1 if n_failed else 0


if __name__ == "__main__":
    sys.exit(main())
