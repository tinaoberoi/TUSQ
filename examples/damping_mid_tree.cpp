/**
 * A simple circuit with amplitude damping in the middle of the trie, compared with the same circuit with bit flip noise.
 *
 * Circuit 1 on 1 qubit: X, bit flip (p), amplitude damping (gamma), bit flip (p).
 *
 * The first bit flip makes the trie branch before the damping gate. The second bit flip makes it branch after.
 * At each leaf of the first trie, the damping gate gets its decay probability from the statevector of that leaf:
 *
 *   X
 *   ├── no flip (1 - p): state |1>, P(decay) = gamma
 *   │     ├── decay    (gamma)     : state |0> ── flip (p) or no flip (1 - p)
 *   │     └── no decay (1 - gamma) : state |1> ── flip (p) or no flip (1 - p)
 *   └── flip (p): state |0>, P(decay) = 0, so all shots of this leaf take the no decay branch
 *         └── no decay             : state |0> ── flip (p) or no flip (1 - p)
 *
 * Expected: P(1) = (1 - p) * ((1 - gamma) * (1 - p) + gamma * p) + p * p
 * With p = 0.1 and gamma = 0.3: P(1) = 0.9 * (0.63 + 0.03) + 0.01 = 0.604.
 *
 * Circuit 2 on 1 qubit: X, bit flip (p), bit flip (gamma), bit flip (p).
 * This is circuit 1 with a bit flip of the same strength in place of the damping gate.
 * A bit flip does not depend on the statevector, so both leaves of the first bit flip get the same probability gamma.
 *
 * Expected: the qubit is 1 if an even number of the 3 flips happen.
 * Let q = p * (1 - gamma) + gamma * (1 - p) be the probability that exactly one of the first two flips happens.
 * Then P(1) = 1 - (q * (1 - p) + p * (1 - q)).
 * With p = 0.1 and gamma = 0.3: q = 0.34 and P(1) = 1 - 0.372 = 0.628.
 *
 * Usage: damping_mid_tree [n_shots] [p] [gamma] [commutation]
 * commutation is 1 (on, the default, the same as the QASM loader) or 0 (off). It applies to both circuits.
 */

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "circuit.hpp"
#include "gate.hpp"
#include "trie_circuit.hpp"

using scalar_type = cuDoubleComplex;

/**
 * @brief Run the circuit from |0> and print the time and the counts next to the expected counts.
 */
static void run_and_print(std::string const& title, TrieCircuit<scalar_type>& c, int n_shots, double p_one) {
    StateVector<scalar_type> sv (1, {0.0, 0.0});
    sv.set_element(0, {1.0, 0.0});

    // We time only the simulation. This includes ER tracking, commutation, the trie and the sampling.
    std::chrono::time_point<std::chrono::steady_clock> const start = std::chrono::steady_clock::now();
    std::vector<custatevecIndex_t> samples = c.circuit_pass_sample(sv, n_shots);
    std::chrono::time_point<std::chrono::steady_clock> const end = std::chrono::steady_clock::now();
    std::chrono::duration<double> const diff = end - start;
    double const time_ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(diff).count();

    int n_one = 0;
    for (custatevecIndex_t idx : samples) {
        n_one += static_cast<int>(idx == 1);
    }

    std::cout << title << "\n";
    std::cout << "  Time taken for circuit pass: " << std::fixed << std::setprecision(3) << time_ms << " milliseconds\n";
    std::cout << "  bitstring   count   expected\n";
    std::cout << "  0           " << std::setw(5) << (n_shots - n_one) << "   " << std::setw(8) << std::setprecision(1) << (1 - p_one) * n_shots << "\n";
    std::cout << "  1           " << std::setw(5) << n_one << "   " << std::setw(8) << p_one * n_shots << "\n\n";
}

int main(int argc, char** argv) {
    int n_shots = (argc > 1) ? std::atoi(argv[1]) : 1000;
    double p = (argc > 2) ? std::atof(argv[2]) : 0.1;
    double gamma = (argc > 3) ? std::atof(argv[3]) : 0.3;
    bool do_commutation = (argc > 4) ? (std::atoi(argv[4]) != 0) : true;
    if (n_shots <= 0 || p < 0.0 || p > 1.0 || gamma < 0.0 || gamma > 1.0) {
        std::cerr << "Usage: " << argv[0] << " [n_shots > 0] [p in [0, 1]] [gamma in [0, 1]] [commutation 0 or 1]\n";
        return EXIT_FAILURE;
    }
    std::cout << "p = " << p << ", gamma = " << gamma << ", " << n_shots << " shots, commutation "
              << (do_commutation ? "on" : "off") << "\n\n";

    // The first GPU call in the program is slow, because CUDA and cuStateVec start up.
    // We run one small circuit first and do not time it, so that this start up time is not in the first result.
    {
        TrieCircuit<scalar_type> c_warm_up {false};
        c_warm_up.add_gate(GateName::X, {0});
        StateVector<scalar_type> sv (1, {0.0, 0.0});
        sv.set_element(0, {1.0, 0.0});
        c_warm_up.circuit_pass_sample(sv, 10);
    }

    // We use the same circuit settings as the QASM loader (parallel), except that commutation can be off
    TrieCircuit<scalar_type> c_damping {true, 0.01f, 1000, do_commutation, 64};
    c_damping.add_gate(GateName::X, {0});
    c_damping.add_gate(GateName::BitFlipNoise, {0}, {}, {}, {p});
    c_damping.add_gate(GateName::AmplitudeDamping, {0}, {}, {gamma});
    c_damping.add_gate(GateName::BitFlipNoise, {0}, {}, {}, {p});
    double const p_one_damping = (1 - p) * ((1 - gamma) * (1 - p) + gamma * p) + p * p;
    run_and_print("Circuit 1: X, bit flip (p), amplitude damping (gamma), bit flip (p)", c_damping, n_shots, p_one_damping);

    TrieCircuit<scalar_type> c_bit_flip {true, 0.01f, 1000, do_commutation, 64};
    c_bit_flip.add_gate(GateName::X, {0});
    c_bit_flip.add_gate(GateName::BitFlipNoise, {0}, {}, {}, {p});
    c_bit_flip.add_gate(GateName::BitFlipNoise, {0}, {}, {}, {gamma});
    c_bit_flip.add_gate(GateName::BitFlipNoise, {0}, {}, {}, {p});
    double const q = p * (1 - gamma) + gamma * (1 - p);
    double const p_one_bit_flip = 1 - (q * (1 - p) + p * (1 - q));
    run_and_print("Circuit 2: X, bit flip (p), bit flip (gamma), bit flip (p)", c_bit_flip, n_shots, p_one_bit_flip);

    return EXIT_SUCCESS;
}
