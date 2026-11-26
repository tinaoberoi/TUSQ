// One QAOA-style layer (p=1) on a 3-node ring. Tests rzz and rx.
// The angles are fixed test values. They are not tuned for MaxCut.
// Expected (exact): about 41.9% 000, 41.9% 111, 2.7% each other string.
OPENQASM 2.0;
include "qelib1.inc";

qreg q[3];
creg c[3];

h q[0];
h q[1];
h q[2];

rzz(0.8) q[0], q[1];
rzz(0.8) q[1], q[2];
rzz(0.8) q[0], q[2];

rx(1.2) q[0];
rx(1.2) q[1];
rx(1.2) q[2];

measure q[0] -> c[0];
measure q[1] -> c[1];
measure q[2] -> c[2];
