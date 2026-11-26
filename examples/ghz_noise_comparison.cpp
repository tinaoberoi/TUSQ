/**
 * Compare two kinds of noise on the same qubit of a 3-qubit GHZ state, with the circuit API.
 *
 * Circuit 1: GHZ, then amplitude damping (gamma) on q[2]. The branch probabilities depend on the statevector.
 *     Damping only moves |1> to |0>, so |000> stays and part of |111> becomes |011>.
 *     Expected: 000 = 1/2, 111 = (1 - gamma)/2, 011 = gamma/2.
 *
 * Circuit 2: GHZ, then bit flip noise (p) on q[2]. The branch probabilities are fixed.
 *     A bit flip moves |0> to |1> and |1> to |0>, so both GHZ terms change.
 *     Expected: 000 = 111 = (1 - p)/2, 100 = 011 = p/2.
 *
 * We use the same noise strength for both, so the difference in the results comes only from the kind of noise.
 * Circuit 1 is also in data/ghz_3_amp_damp.qasm (with gamma = 0.2).
 *
 * Usage: ghz_noise_comparison [n_shots] [noise strength]
 */

#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "circuit.hpp"
#include "gate.hpp"
#include "trie_circuit.hpp"

using scalar_type = cuDoubleComplex;

static int constexpr n_qubits = 10;

/**
 * @brief Make the bitstring of a basis state index, with the highest qubit first (the same as tusq).
 */
static std::string to_bitstring(custatevecIndex_t idx) {
    std::string s(n_qubits, '0');
    for (int i = 0; i < n_qubits; i++) {
        s[n_qubits - 1 - i] = '0' + static_cast<char>((idx >> i) & 1);
    }
    return s;
}

/**
 * @brief Add the GHZ gates: H q[0], CX q[0] -> q[1], CX q[1] -> q[2].
 */
static void add_ghz_gates(TrieCircuit<scalar_type>& c) {
    c.add_gate(GateName::H, {0});
    for (int i = 1; i < n_qubits; i++) {
        c.add_gate(GateName::Cx, {i}, {i-1});
    }
}

/**
 * @brief Run the circuit from |000> and print the counts next to the expected counts.
 */
static void run_and_print(std::string const& title,
    TrieCircuit<scalar_type>& c,
    int n_shots,
    std::map<std::string, double> const& expected_probabilities) {

    StateVector<scalar_type> sv (n_qubits, {0.0, 0.0});
    sv.set_element(0, {1.0, 0.0});

    // We time only the simulation. This includes ER tracking, commutation, the trie and the sampling.
    std::chrono::time_point<std::chrono::steady_clock> const start = std::chrono::steady_clock::now();
    std::vector<custatevecIndex_t> samples = c.circuit_pass_sample(sv, n_shots);
    std::chrono::time_point<std::chrono::steady_clock> const end = std::chrono::steady_clock::now();
    std::chrono::duration<double> const diff = end - start;
    double const time_ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(diff).count();

    std::map<std::string, int> counts;
    for (custatevecIndex_t idx : samples) {
        counts[to_bitstring(idx)] += 1;
    }

    // Print all bitstrings that we expect or that we got
    std::map<std::string, double> rows = expected_probabilities;
    for (auto const& p : counts) {
        rows.emplace(p.first, 0.0);
    }

    std::cout << title << "\n";
    std::cout << "  Time taken for circuit pass: " << std::fixed << std::setprecision(3) << time_ms << " milliseconds\n";
    std::cout << "  bitstring   count   expected\n";
    for (auto const& p : rows) {
        int count = counts.count(p.first) ? counts.at(p.first) : 0;
        std::cout << "  " << p.first << "         "
                  << std::setw(5) << count << "   "
                  << std::setw(8) << std::fixed << std::setprecision(1) << p.second * n_shots << "\n";
    }
    std::cout << "\n";
}

int main(int argc, char** argv) {
    int n_shots = (argc > 1) ? std::atoi(argv[1]) : 1000;
    double strength = (argc > 2) ? std::atof(argv[2]) : 0.2;
    if (n_shots <= 0 || strength < 0.0 || strength > 1.0) {
        std::cerr << "Usage: " << argv[0] << " [n_shots > 0] [noise strength in [0, 1]]\n";
        return EXIT_FAILURE;
    }
    std::cout << "GHZ on 3 qubits, noise on q[2] with strength " << strength << ", " << n_shots << " shots\n\n";

    // The first GPU call in the program is slow, because CUDA and cuStateVec start up.
    // We run one small circuit first and do not time it, so that this start up time is not in the first result.
    {
        TrieCircuit<scalar_type> c_warm_up {false};
        add_ghz_gates(c_warm_up);
        StateVector<scalar_type> sv (n_qubits, {0.0, 0.0});
        sv.set_element(0, {1.0, 0.0});
        c_warm_up.circuit_pass_sample(sv, 10);
    }

    // We use the same circuit settings as the QASM loader: parallel, with commutation
    TrieCircuit<scalar_type> c_damping {true, 0.01f, 1000, true, 64};
    c_damping.add_gate(GateName::AmplitudeDamping, {2}, {}, {strength}); 
    add_ghz_gates(c_damping);
    run_and_print("Circuit 1: amplitude damping on q[2]", c_damping, n_shots, {
        {"000", 0.5},
        {"111", (1.0 - strength) / 2},
        {"011", strength / 2}
    });

    TrieCircuit<scalar_type> c_bit_flip {true, 0.01f, 1000, true, 64};
    c_bit_flip.add_gate(GateName::BitFlipNoise, {2}, {}, {}, {strength}); 
    add_ghz_gates(c_bit_flip);
    run_and_print("Circuit 2: bit flip noise on q[2]", c_bit_flip, n_shots, {
        {"000", (1.0 - strength) / 2},
        {"111", (1.0 - strength) / 2},
        {"100", strength / 2},
        {"011", strength / 2}
    });

    return EXIT_SUCCESS;
}
