// 3-qubit GHZ state with amplitude damping (gamma = 0.2) on q[2].
// Expected: about 50% 000, 40% 111 and 10% 011. Damping moves |111> to |011>, and never moves |000>.
OPENQASM 2.0;
include "qelib1.inc";

qreg q[3];
creg c[3];

h q[0];
cx q[0], q[1];
cx q[1], q[2];
amp_damp(0.2) q[2];

measure q[0] -> c[0];
measure q[1] -> c[1];
measure q[2] -> c[2];
