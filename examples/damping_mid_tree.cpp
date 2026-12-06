/**
 * Compares state dependent amplitude damping with a non-invertible gate with fixed probabilities (P(decay) = gamma / 2).
 * Circuit on qubit 0: X, bit flip (p), H, damping (gamma), H, bit flip (p). P(decay) is gamma / 2 at each leaf.
 * After each noise gate, n_layers layers of H and a CX chain act on qubits 1 to n_qubits - 1, to add GPU work.
 * Each H has depolarizing noise and each CX has 2 qubit depolarizing noise in front of it. All noise uses p.
 * Expected: P(qubit 0 = 1) = (1 + (1 - 2p)^2 * (1 - 4p / 3)^2 * sqrt(1 - gamma)) / 2. 32 threads for ER tracking.
 * Usage: damping_mid_tree [n_shots = 10000] [p = 0.01] [gamma = 0.001] [commutation = 1] [n_qubits = 15]
 *                         [n_layers = 5]
 */

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#include "circuit.hpp"
#include "gate.hpp"
#include "trie_circuit.hpp"

using scalar_type = cuDoubleComplex;

/**
 * @brief Run the circuit from |0...0> and print the time and the counts of qubit 0 next to the expected counts.
 */
static void run_and_print(std::string const& title, TrieCircuit<scalar_type>& c, int n_qubits, int n_shots, double p_one) {
    StateVector<scalar_type> sv (n_qubits, {0.0, 0.0});
    sv.set_element(0, {1.0, 0.0});

    // We time only the simulation. This includes ER tracking, commutation, the trie and the sampling.
    std::chrono::time_point<std::chrono::steady_clock> const start = std::chrono::steady_clock::now();
    // The last argument is the number of threads for ER tracking and commutation. The default is 64.
    std::vector<custatevecIndex_t> samples = c.circuit_pass_sample(sv, n_shots, true, std::nullopt, false, 32);
    std::chrono::time_point<std::chrono::steady_clock> const end = std::chrono::steady_clock::now();
    std::chrono::duration<double> const diff = end - start;
    double const time_ms = std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(diff).count();

    int n_one = 0;
    for (custatevecIndex_t idx : samples) {
        // Qubit 0 is the lowest bit of the index
        n_one += static_cast<int>((idx & 1) == 1);
    }

    std::cout << title << "\n";
    std::cout << "  Time taken for circuit pass: " << std::fixed << std::setprecision(3) << time_ms << " milliseconds\n";
    std::cout << "  qubit 0     count   expected\n";
    std::cout << "  0           " << std::setw(5) << (n_shots - n_one) << "   " << std::setw(8) << std::setprecision(1) << (1 - p_one) * n_shots << "\n";
    std::cout << "  1           " << std::setw(5) << n_one << "   " << std::setw(8) << p_one * n_shots << "\n\n";
}

/**
 * @brief Add H on a qubit. If d > 0, add depolarizing noise (probability d) in front of the H gate.
 */
static void add_noisy_h(TrieCircuit<scalar_type>& c, int qubit, double d) {
    if (d > 0.0) {
        c.add_gate(GateName::DepolarizingNoise, {qubit}, {}, {}, {d});
    }
    c.add_gate(GateName::H, {qubit});
}

/**
 * @brief Add CX (control, target). If d > 0, add 2 qubit depolarizing noise (probability d) in front of the CX gate.
 */
static void add_noisy_cx(TrieCircuit<scalar_type>& c, int control, int target, double d) {
    if (d > 0.0) {
        c.add_gate(GateName::DepolarizingNoise2Qubit, {control, target}, {}, {}, {d});
    }
    c.add_gate(GateName::Cx, {target}, {control});
}

/**
 * @brief Add layers of gates on qubits 1 to n_qubits - 1, to give the GPU more work.
 * A layer is H on each of these qubits, then a chain of CX gates (control i, target i + 1).
 * If d > 0, each gate has depolarizing noise in front of it.
 * The gates do not touch qubit 0.
 */
static void add_layers(TrieCircuit<scalar_type>& c, int n_qubits, int n_layers, double p) {
    for (int layer = 0; layer < n_layers; layer++) {
        for (int i = 1; i < n_qubits; i++) {
            add_noisy_h(c, i, p);
        }
        for (int i = 1; i + 1 < n_qubits; i++) {
            add_noisy_cx(c, i, i + 1, p);
        }
    }
}

/**
 * @brief Build X, bit flip (p), H, damping (gamma), H, bit flip (p) on qubit 0, with layers after each noise gate.
 * Each H and CX gate has depolarizing noise (probability p) in front of it.
 * @param damping_gate AmplitudeDamping or FixedProbabilityAmplitudeDamping.
 */
static void build_circuit(TrieCircuit<scalar_type>& c, GateName damping_gate, int n_qubits, int n_layers, double p, double gamma) {
    c.add_gate(GateName::X, {0});
    c.add_gate(GateName::BitFlipNoise, {0}, {}, {}, {p});
    add_layers(c, n_qubits, n_layers, p);
    add_noisy_h(c, 0, p);
    if (damping_gate == GateName::FixedProbabilityAmplitudeDamping) {
        // P(qubit 0 = 1) is 1/2 at both leaves, so the fixed decay probability is gamma / 2
        c.add_gate(GateName::FixedProbabilityAmplitudeDamping, {0}, {}, {gamma}, {gamma / 2});
    } else {
        c.add_gate(GateName::AmplitudeDamping, {0}, {}, {gamma});
    }
    add_layers(c, n_qubits, n_layers, p);
    add_noisy_h(c, 0, p);
    c.add_gate(GateName::BitFlipNoise, {0}, {}, {}, {p});
    add_layers(c, n_qubits, n_layers, p);
}

int main(int argc, char** argv) {
    int n_shots = (argc > 1) ? std::atoi(argv[1]) : 10000;
    double p = (argc > 2) ? std::atof(argv[2]) : 0.01;
    double gamma = (argc > 3) ? std::atof(argv[3]) : 0.001;
    bool do_commutation = (argc > 4) ? (std::atoi(argv[4]) != 0) : true;
    int n_qubits = (argc > 5) ? std::atoi(argv[5]) : 15;
    int n_layers = (argc > 6) ? std::atoi(argv[6]) : 5;
    if (n_shots <= 0 || p < 0.0 || p > 1.0 || gamma < 0.0 || gamma > 1.0 || n_qubits < 1 || n_layers < 0) {
        std::cerr << "Usage: " << argv[0] << " [n_shots > 0, default 10000] [p in [0, 1], default 0.01]"
                  << " [gamma in [0, 1], default 0.001] [commutation 0 or 1, default 1]"
                  << " [n_qubits >= 1, default 15] [n_layers >= 0, default 5]\n";
        return EXIT_FAILURE;
    }
    std::cout << "p = " << p << ", gamma = " << gamma << ", " << n_shots << " shots, commutation "
              << (do_commutation ? "on" : "off") << ", " << n_qubits << " qubits, " << n_layers << " layers\n\n";

    // The first GPU call in the program is slow, because CUDA and cuStateVec start up.
    // We run one small circuit first and do not time it, so that this start up time is not in the first result.
    {
        TrieCircuit<scalar_type> c_warm_up {false};
        c_warm_up.add_gate(GateName::X, {0});
        StateVector<scalar_type> sv (1, {0.0, 0.0});
        sv.set_element(0, {1.0, 0.0});
        c_warm_up.circuit_pass_sample(sv, 10);
    }

    // The trie traversal is serial in both circuits (parallelize is false), because the state dependent path is always
    // serial. circuit_pass_sample() uses 32 threads for ER tracking and commutation in both circuits.
    // Commutation can be on or off. Smart sampling is off: 0.0 and -1 are the defaults, and do_smart_sampling is false.
    TrieCircuit<scalar_type> c_damping {false, 0.0f, -1, do_commutation, 1};
    build_circuit(c_damping, GateName::AmplitudeDamping, n_qubits, n_layers, p, gamma);
    // The depolarizing noise in front of the 2 H gates on qubit 0 multiplies the Bloch vector by (1 - 4p / 3) two times
    double const shrink = 1 - 4 * p / 3;
    double const p_one = (1 + (1 - 2 * p) * (1 - 2 * p) * shrink * shrink * std::sqrt(1 - gamma)) / 2;
    run_and_print("Circuit 1: X, bit flip (p), H, amplitude damping (gamma), H, bit flip (p)", c_damping, n_qubits, n_shots, p_one);

    TrieCircuit<scalar_type> c_fixed {false, 0.0f, -1, do_commutation, 1};
    build_circuit(c_fixed, GateName::FixedProbabilityAmplitudeDamping, n_qubits, n_layers, p, gamma);
    run_and_print("Circuit 2: X, bit flip (p), H, fixed probability amplitude damping (gamma), H, bit flip (p)", c_fixed, n_qubits, n_shots, p_one);

    return EXIT_SUCCESS;
}
