// Single-qubit rotations.
// ry(pi/2) puts q[0] in an equal superposition. rx(pi) flips q[1].
// Expected: about 50% 10 and 50% 11 (bits are printed as c[1] c[0]).
OPENQASM 2.0;
include "qelib1.inc";

qreg q[2];
creg c[2];

ry(pi/2) q[0];
rx(pi) q[1];

measure q[0] -> c[0];
measure q[1] -> c[1];
