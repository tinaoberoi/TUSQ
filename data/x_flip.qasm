// Deterministic bit flips on q[0] and q[2].
// Expected: 100% 101 (bits are printed as c[2] c[1] c[0]).
OPENQASM 2.0;
include "qelib1.inc";

qreg q[3];
creg c[3];

x q[0];
x q[2];

measure q[0] -> c[0];
measure q[1] -> c[1];
measure q[2] -> c[2];
