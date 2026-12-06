/**
 * This suite of tests checks the amplitude damping noise gate.
 * We check the constructor, the branch probabilities, the statevector after each branch,
 * the split of shots between branches, the circuit and QASM wiring,
 * ER tracking and commutation on a gate range (segment), and the full trie simulation.
 */

#include <cuda_runtime_api.h> // CUDA API
#include <cuComplex.h>        // Complex numbers
#include <custatevec.h>       // Quantum state vector operations
#include <stdio.h>
#include <stdlib.h>
#include <cmath>
#include <vector>
#include <stdexcept>
#include <CUnit/Basic.h>
#include <cstring>
#include <fstream>
#include <unistd.h>
#include "state_dependent_noise.hpp"
#include "circuit.hpp"
#include "trie_circuit.hpp"

using scalar_type = cuDoubleComplex;

/**
 * @brief Function to compare two complex numbers with a tolerance.
 */
bool complex_equal(cuDoubleComplex a, cuDoubleComplex b, double epsilon = 1e-9) {
    return (std::abs(cuCreal(a) - cuCreal(b)) < epsilon) &&
           (std::abs(cuCimag(a) - cuCimag(b)) < epsilon);
}

/**
 * @brief Compare a statevector on the CPU with the expected values, and print any mismatch.
 */
void check_statevector(std::vector<scalar_type> const& actual, std::vector<scalar_type> const& expected) {
    CU_ASSERT_EQUAL(actual.size(), expected.size());
    for (std::size_t i = 0; i < expected.size(); i++) {
        CU_ASSERT_TRUE(complex_equal(actual[i], expected[i]));
        if (!complex_equal(actual[i], expected[i])) {
            printf("Mismatch at index %zu: Expected { %f, %f } but got { %f, %f }\n",
                   i, cuCreal(expected[i]), cuCimag(expected[i]),
                   cuCreal(actual[i]), cuCimag(actual[i]));
        }
    }
}

/**
 * @brief Apply one branch to a copy of the given statevector, and return the statevector on the CPU.
 */
std::vector<scalar_type> apply_branch_to_copy(std::vector<scalar_type> const& values, AmplitudeDampingNoise<scalar_type> const& noise, int32_t branch_idx) {
    StateVector<scalar_type> sv {values};
    sv.init_computation_sv();
    std::vector<double> branch_probabilities = noise.get_branch_probabilities(sv);
    noise.apply_branch(sv, branch_idx, branch_probabilities[branch_idx]);
    sv.deinit_computation_sv();
    return sv.get_statevec_values();
}

/**
 * @brief The constructor stores gamma, and rejects bad arguments.
 */
void test_constructor() {
    AmplitudeDampingNoise<scalar_type> noise({}, {0}, {0.25});
    CU_ASSERT_DOUBLE_EQUAL(noise.get_gamma(), 0.25, 1e-12);
    CU_ASSERT_EQUAL(noise.get_gate_id(), GateName::AmplitudeDamping);
    CU_ASSERT_EQUAL(noise.get_num_branches(), 2u);
    CU_ASSERT_FALSE(noise.is_invertible());

    // ER tracking must see exactly one fixed realization for this gate
    CU_ASSERT_EQUAL(noise.get_possibilities(), 1u);

    bool threw = false;
    try { AmplitudeDampingNoise<scalar_type> bad({}, {0}, {1.5}); } catch (std::runtime_error const&) { threw = true; }
    CU_ASSERT_TRUE(threw);

    threw = false;
    try { AmplitudeDampingNoise<scalar_type> bad({}, {0}, {}); } catch (std::runtime_error const&) { threw = true; }
    CU_ASSERT_TRUE(threw);

    threw = false;
    try { AmplitudeDampingNoise<scalar_type> bad({1}, {0}, {0.1}); } catch (std::runtime_error const&) { threw = true; }
    CU_ASSERT_TRUE(threw);

    threw = false;
    try { AmplitudeDampingNoise<scalar_type> bad({}, {0, 1}, {0.1}); } catch (std::runtime_error const&) { threw = true; }
    CU_ASSERT_TRUE(threw);
}

/**
 * @brief The decay probability is gamma * P(qubit = 1).
 */
void test_branch_probabilities() {
    double gamma = 0.3;
    AmplitudeDampingNoise<scalar_type> noise({}, {0}, {gamma});

    // |0> never decays
    StateVector<scalar_type> sv_zero {{{1.0, 0.0}, {0.0, 0.0}}};
    sv_zero.init_computation_sv();
    std::vector<double> p = noise.get_branch_probabilities(sv_zero);
    sv_zero.deinit_computation_sv();
    CU_ASSERT_DOUBLE_EQUAL(p[0], 1.0, 1e-12);
    CU_ASSERT_DOUBLE_EQUAL(p[1], 0.0, 1e-12);

    // |1> decays with probability gamma
    StateVector<scalar_type> sv_one {{{0.0, 0.0}, {1.0, 0.0}}};
    sv_one.init_computation_sv();
    p = noise.get_branch_probabilities(sv_one);
    sv_one.deinit_computation_sv();
    CU_ASSERT_DOUBLE_EQUAL(p[0], 1.0 - gamma, 1e-12);
    CU_ASSERT_DOUBLE_EQUAL(p[1], gamma, 1e-12);

    // 0.6|0> + 0.8i|1> decays with probability gamma * 0.64
    StateVector<scalar_type> sv_mixed {{{0.6, 0.0}, {0.0, 0.8}}};
    sv_mixed.init_computation_sv();
    p = noise.get_branch_probabilities(sv_mixed);
    sv_mixed.deinit_computation_sv();
    CU_ASSERT_DOUBLE_EQUAL(p[1], gamma * 0.64, 1e-12);
    CU_ASSERT_DOUBLE_EQUAL(p[0] + p[1], 1.0, 1e-12);
}

/**
 * @brief Each branch applies its Kraus operator and normalizes, on a single qubit.
 */
void test_apply_branch_single_qubit() {
    double gamma = 0.3;
    AmplitudeDampingNoise<scalar_type> noise({}, {0}, {gamma});
    std::vector<scalar_type> psi = {{0.6, 0.0}, {0.0, 0.8}};

    // K0: (0.6, 0.8i * sqrt(1 - gamma)) / sqrt(p0)
    double p0 = 1.0 - gamma * 0.64;
    std::vector<scalar_type> expected_k0 = {{0.6 / std::sqrt(p0), 0.0}, {0.0, 0.8 * std::sqrt(1.0 - gamma) / std::sqrt(p0)}};
    check_statevector(apply_branch_to_copy(psi, noise, 0), expected_k0);

    // K1: the |1> part moves to |0>, and keeps its phase
    std::vector<scalar_type> expected_k1 = {{0.0, 1.0}, {0.0, 0.0}};
    check_statevector(apply_branch_to_copy(psi, noise, 1), expected_k1);
}

/**
 * @brief Damping acts only on the target qubit of a two qubit state.
 * We use the Bell state (|00> + |11>) / sqrt(2) and damp qubit 1. Index = q0 + 2 * q1.
 */
void test_apply_branch_two_qubit() {
    double gamma = 0.4;
    AmplitudeDampingNoise<scalar_type> noise({}, {1}, {gamma});
    double r = 1.0 / std::sqrt(2.0);
    std::vector<scalar_type> bell = {{r, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {r, 0.0}};

    // K0: (|00> + sqrt(1 - gamma)|11>) / norm
    double norm = std::sqrt(0.5 + 0.5 * (1.0 - gamma));
    std::vector<scalar_type> expected_k0 = {{r / norm, 0.0}, {0.0, 0.0}, {0.0, 0.0}, {r * std::sqrt(1.0 - gamma) / norm, 0.0}};
    check_statevector(apply_branch_to_copy(bell, noise, 0), expected_k0);

    // K1: |11> decays to |01> (q0 = 1, q1 = 0), which is index 1
    std::vector<scalar_type> expected_k1 = {{0.0, 0.0}, {1.0, 0.0}, {0.0, 0.0}, {0.0, 0.0}};
    check_statevector(apply_branch_to_copy(bell, noise, 1), expected_k1);
}

/**
 * @brief The inverse and zero probability branches are rejected.
 */
void test_invalid_application() {
    AmplitudeDampingNoise<scalar_type> noise({}, {0}, {0.3});
    StateVector<scalar_type> sv {{{1.0, 0.0}, {0.0, 0.0}}};
    sv.init_computation_sv();

    bool threw = false;
    try { noise.apply_gate(sv, 0, true); } catch (std::runtime_error const&) { threw = true; }
    CU_ASSERT_TRUE(threw);

    // |0> cannot decay, so branch 1 has zero probability
    threw = false;
    try { noise.apply_gate(sv, 1, false); } catch (std::runtime_error const&) { threw = true; }
    CU_ASSERT_TRUE(threw);

    sv.deinit_computation_sv();
}

/**
 * @brief The shots are split correctly between the branches.
 */
void test_split_shots() {
    AmplitudeDampingNoise<scalar_type> noise({}, {0}, {0.3});

    // Fixed cases
    std::vector<int> shots = noise.split_shots(100, {1.0, 0.0});
    CU_ASSERT_EQUAL(shots[0], 100);
    CU_ASSERT_EQUAL(shots[1], 0);
    shots = noise.split_shots(100, {0.0, 1.0});
    CU_ASSERT_EQUAL(shots[0], 0);
    CU_ASSERT_EQUAL(shots[1], 100);
    shots = noise.split_shots(0, {0.5, 0.5});
    CU_ASSERT_EQUAL(shots[0] + shots[1], 0);

    // Random case: the counts always add up, and the mean is close to n * p.
    // Over 1000 trials of 1000 shots, the standard deviation of the total is sqrt(1e6 * 0.3 * 0.7) = 458.
    int n_trials = 1000;
    int n_shots = 1000;
    long long total_branch_1 = 0;
    for (int i = 0; i < n_trials; i++) {
        shots = noise.split_shots(n_shots, {0.7, 0.3});
        CU_ASSERT_EQUAL(shots[0] + shots[1], n_shots);
        total_branch_1 += shots[1];
    }
    double expected = 0.3 * n_trials * n_shots;
    CU_ASSERT_TRUE(std::abs(total_branch_1 - expected) < 5 * 458.0);

    // Two splits in a row must not be identical every time (checks that the generator is not reseeded)
    int n_same = 0;
    for (int i = 0; i < 20; i++) {
        std::vector<int> a = noise.split_shots(n_shots, {0.5, 0.5});
        std::vector<int> b = noise.split_shots(n_shots, {0.5, 0.5});
        n_same += static_cast<int>(a == b);
    }
    CU_ASSERT_TRUE(n_same < 20);
}

/**
 * @brief add_gate() makes an AmplitudeDampingNoise gate, and the circuit knows that it has state dependent noise.
 */
void test_add_gate() {
    QuantumCircuit<scalar_type> c {false};
    c.add_gate(GateName::H, {0});
    CU_ASSERT_FALSE(c.has_state_dependent_noise());

    c.add_gate(GateName::AmplitudeDamping, {0}, {}, {0.2});
    CU_ASSERT_TRUE(c.has_state_dependent_noise());
    CU_ASSERT_EQUAL(c.get_num_gates(), 2u);

    auto const* noise = dynamic_cast<AmplitudeDampingNoise<scalar_type> const*>(c.get_gates()[1].get());
    CU_ASSERT_PTR_NOT_NULL(noise);
    if (noise != nullptr) {
        CU_ASSERT_DOUBLE_EQUAL(noise->get_gamma(), 0.2, 1e-12);
    }
}

/**
 * @brief The plain circuit paths must stop with an error, because they sample all realizations before the circuit pass.
 * Without this check, the gate would always take branch 0, which gives wrong results without any error.
 * The trie path supports state dependent noise, but not with precomputed realizations or smart sampling.
 */
void test_unsupported_paths_throw() {
    QuantumCircuit<scalar_type> c {false};
    c.add_gate(GateName::X, {0});
    c.add_gate(GateName::AmplitudeDamping, {0}, {}, {0.2});
    StateVector<scalar_type> sv {{{1.0, 0.0}, {0.0, 0.0}}};

    bool threw = false;
    try { c.circuit_pass_sample(sv, 10); } catch (std::runtime_error const&) { threw = true; }
    CU_ASSERT_TRUE(threw);

    threw = false;
    try { c.circuit_pass(sv); } catch (std::runtime_error const&) { threw = true; }
    CU_ASSERT_TRUE(threw);

    TrieCircuit<scalar_type> t {false};
    t.add_gate(GateName::X, {0});
    t.add_gate(GateName::AmplitudeDamping, {0}, {}, {0.2});

    threw = false;
    StateVector<scalar_type> sv_realizations {{{1.0, 0.0}, {0.0, 0.0}}};
    std::map<std::vector<uint8_t>, int> realizations {{{0, 0}, 10}};
    try { t.circuit_pass_sample(sv_realizations, 10, true, realizations); } catch (std::runtime_error const&) { threw = true; }
    CU_ASSERT_TRUE(threw);

    threw = false;
    StateVector<scalar_type> sv_smart {{{1.0, 0.0}, {0.0, 0.0}}};
    try { t.circuit_pass_sample(sv_smart, 10, true, std::nullopt, true); } catch (std::runtime_error const&) { threw = true; }
    CU_ASSERT_TRUE(threw);
}

/**
 * @brief Run a trie circuit from |0...0> and return the fraction of shots for each basis state.
 * We also check that the number of samples is n_shots.
 */
std::vector<double> run_trie_circuit(TrieCircuit<scalar_type>& t, int n_qubits, int n_shots) {
    StateVector<scalar_type> sv (n_qubits, {0.0, 0.0});
    sv.set_element(0, {1.0, 0.0});
    std::vector<custatevecIndex_t> samples = t.circuit_pass_sample(sv, n_shots);
    CU_ASSERT_EQUAL(samples.size(), static_cast<std::size_t>(n_shots));

    std::vector<double> fractions(1 << n_qubits, 0.0);
    for (custatevecIndex_t idx : samples) {
        fractions[idx] += 1.0 / n_shots;
    }
    return fractions;
}

// The tolerance for a fraction from 20000 shots. One standard deviation is at most 0.0036.
static int constexpr n_trie_shots = 20000;
static double constexpr fraction_tolerance = 0.02;

/**
 * @brief X then amp_damp(0.3) decays to |0> in 30% of shots. amp_damp(1.0) always decays.
 */
void test_trie_decay_from_one() {
    TrieCircuit<scalar_type> t {false};
    t.add_gate(GateName::X, {0});
    t.add_gate(GateName::AmplitudeDamping, {0}, {}, {0.3});
    std::vector<double> f = run_trie_circuit(t, 1, n_trie_shots);
    CU_ASSERT_TRUE(std::abs(f[0] - 0.3) < fraction_tolerance);

    TrieCircuit<scalar_type> t_full {false};
    t_full.add_gate(GateName::X, {0});
    t_full.add_gate(GateName::AmplitudeDamping, {0}, {}, {1.0});
    f = run_trie_circuit(t_full, 1, 1000);
    CU_ASSERT_DOUBLE_EQUAL(f[0], 1.0, 1e-9);
}

/**
 * @brief H, amp_damp(0.36), H gives P(0) = 1/2 + sqrt(1 - 0.36)/2 = 0.9.
 * This checks that the no decay branch keeps the coherence between |0> and |1>.
 * A full measurement in the middle would give P(0) = 0.5.
 */
void test_trie_coherence() {
    TrieCircuit<scalar_type> t {false};
    t.add_gate(GateName::H, {0});
    t.add_gate(GateName::AmplitudeDamping, {0}, {}, {0.36});
    t.add_gate(GateName::H, {0});
    std::vector<double> f = run_trie_circuit(t, 1, n_trie_shots);
    CU_ASSERT_TRUE(std::abs(f[0] - 0.9) < fraction_tolerance);
}

/**
 * @brief Two damping gates one after the other make an empty segment between them.
 * X, amp_damp(0.3), amp_damp(0.5) gives P(1) = 0.7 * 0.5 = 0.35.
 */
void test_trie_empty_segment() {
    TrieCircuit<scalar_type> t {false};
    t.add_gate(GateName::X, {0});
    t.add_gate(GateName::AmplitudeDamping, {0}, {}, {0.3});
    t.add_gate(GateName::AmplitudeDamping, {0}, {}, {0.5});
    std::vector<double> f = run_trie_circuit(t, 1, n_trie_shots);
    CU_ASSERT_TRUE(std::abs(f[1] - 0.35) < fraction_tolerance);
}

/**
 * @brief A damping gate as the first gate. On |0> it does nothing, so amp_damp(0.5), X always gives |1>.
 */
void test_trie_damping_first() {
    TrieCircuit<scalar_type> t {false};
    t.add_gate(GateName::AmplitudeDamping, {0}, {}, {0.5});
    t.add_gate(GateName::X, {0});
    std::vector<double> f = run_trie_circuit(t, 1, 1000);
    CU_ASSERT_DOUBLE_EQUAL(f[1], 1.0, 1e-9);
}

/**
 * @brief Damping together with bit flip noise in the segments before and after it.
 * X, flip(0.2), amp_damp(0.5), flip(0.1):
 * P(1) is 0.8 after the first flip, 0.4 after the damping, and 0.4 * 0.9 + 0.6 * 0.1 = 0.42 at the end.
 * We use the same circuit settings as the QASM loader (parallel, commutation on), so we also check that these work.
 */
void test_trie_with_bit_flips() {
    TrieCircuit<scalar_type> t {true, 0.01f, 1000, true, 64};
    t.add_gate(GateName::X, {0});
    t.add_gate(GateName::BitFlipNoise, {0}, {}, {}, {0.2});
    t.add_gate(GateName::AmplitudeDamping, {0}, {}, {0.5});
    t.add_gate(GateName::BitFlipNoise, {0}, {}, {}, {0.1});
    std::vector<double> f = run_trie_circuit(t, 1, n_trie_shots);
    CU_ASSERT_TRUE(std::abs(f[1] - 0.42) < fraction_tolerance);
}

/**
 * @brief Damping on one qubit of a Bell state.
 * H q0, cx q0 q1, amp_damp(0.4) q1 gives |00> 0.5, |11> 0.5 * 0.6 = 0.3, and q0 = 1, q1 = 0 (index 1) 0.2.
 * Then a second damping on q0 after an X on q1 checks a second level of recursion on a different qubit.
 */
void test_trie_two_qubits() {
    TrieCircuit<scalar_type> t {false};
    t.add_gate(GateName::H, {0});
    t.add_gate(GateName::X, {1}, {0});
    t.add_gate(GateName::AmplitudeDamping, {1}, {}, {0.4});
    std::vector<double> f = run_trie_circuit(t, 2, n_trie_shots);
    CU_ASSERT_TRUE(std::abs(f[0] - 0.5) < fraction_tolerance);
    CU_ASSERT_TRUE(std::abs(f[1] - 0.2) < fraction_tolerance);
    CU_ASSERT_TRUE(std::abs(f[2] - 0.0) < 1e-9);
    CU_ASSERT_TRUE(std::abs(f[3] - 0.3) < fraction_tolerance);

    // Add X q1, amp_damp(0.5) q0. The states before the second damping are
    // |10> (index 2) 0.5, |01> (index 1) 0.3, |11> (index 3) 0.2.
    // The damping moves half of the q0 = 1 states to q0 = 0: index 1 -> 0, index 3 -> 2.
    t.add_gate(GateName::X, {1});
    t.add_gate(GateName::AmplitudeDamping, {0}, {}, {0.5});
    f = run_trie_circuit(t, 2, n_trie_shots);
    CU_ASSERT_TRUE(std::abs(f[0] - 0.15) < fraction_tolerance);
    CU_ASSERT_TRUE(std::abs(f[1] - 0.15) < fraction_tolerance);
    CU_ASSERT_TRUE(std::abs(f[2] - 0.6) < fraction_tolerance);
    CU_ASSERT_TRUE(std::abs(f[3] - 0.1) < fraction_tolerance);
}

/**
 * @brief The QASM loader with depolarizing noise (-d) does not add noise after amp_damp.
 */
void test_qasm_loader_skips_noise_after_amp_damp() {
    char const* const contents = "OPENQASM 2.0;\n" \
    "qreg q[2];\n" \
    "h q[0];\n" \
    "amp_damp(0.1) q[0];\n" \
    "cx q[0], q[1];\n";

    char tmp_filename[] = "/tmp/test_amp_damp_XXXXXX";
    int fd = mkstemp(tmp_filename);
    CU_ASSERT_TRUE(fd != -1);
    if (fd == -1) {
        return;
    }
    close(fd);
    std::ofstream tmp_file (tmp_filename, std::ios::out);
    tmp_file.write(contents, std::strlen(contents));
    tmp_file.close();

    auto p = parse_qasm_file_trie<scalar_type>(tmp_filename, false, true, 0.01f);
    std::remove(tmp_filename);

    // h, depolarizing, amp_damp, cx, depolarizing. There is no depolarizing gate after amp_damp.
    // cx has one target qubit (the control is separate), so the loader adds single qubit depolarizing on the target.
    std::vector<std::unique_ptr<QuantumGate<scalar_type>>> const& gates = p.second.get_gates();
    CU_ASSERT_EQUAL(gates.size(), 5u);
    if (gates.size() == 5) {
        CU_ASSERT_EQUAL(gates[0]->get_gate_id(), GateName::H);
        CU_ASSERT_EQUAL(gates[1]->get_gate_id(), GateName::DepolarizingNoise);
        CU_ASSERT_EQUAL(gates[2]->get_gate_id(), GateName::AmplitudeDamping);
        CU_ASSERT_EQUAL(gates[3]->get_gate_id(), GateName::X);
        CU_ASSERT_EQUAL(gates[4]->get_gate_id(), GateName::DepolarizingNoise);
    }
}

/**
 * @brief get_segment_end() stops before each state dependent noise gate.
 */
void test_segment_end() {
    QuantumCircuit<scalar_type> c {false};
    c.add_gate(GateName::H, {0});                                 // 0
    c.add_gate(GateName::BitFlipNoise, {0}, {}, {}, {0.1});           // 1
    c.add_gate(GateName::AmplitudeDamping, {0}, {}, {0.2});       // 2
    c.add_gate(GateName::X, {0});                                 // 3
    c.add_gate(GateName::AmplitudeDamping, {1}, {}, {0.2});       // 4
    c.add_gate(GateName::BitFlipNoise, {1}, {}, {}, {0.1});           // 5

    CU_ASSERT_EQUAL(c.get_segment_end(0), 2u);
    CU_ASSERT_EQUAL(c.get_segment_end(2), 2u);
    CU_ASSERT_EQUAL(c.get_segment_end(3), 4u);
    CU_ASSERT_EQUAL(c.get_segment_end(5), 6u);
    CU_ASSERT_EQUAL(c.get_segment_end(6), 6u);

    // A circuit without state dependent noise is one segment
    QuantumCircuit<scalar_type> c_plain {false};
    c_plain.add_gate(GateName::H, {0});
    c_plain.add_gate(GateName::BitFlipNoise, {0}, {}, {}, {0.1});
    CU_ASSERT_EQUAL(c_plain.get_segment_end(0), 2u);
}

/**
 * @brief ER tracking on a gate range gives realizations of the range length, with the correct noise frequency.
 */
void test_segment_realizations() {
    int n_shots = 100000;
    QuantumCircuit<scalar_type> c {false};
    c.add_gate(GateName::BitFlipNoise, {0}, {}, {}, {0.5});           // 0
    c.add_gate(GateName::AmplitudeDamping, {0}, {}, {0.2});       // 1
    c.add_gate(GateName::H, {1});                                 // 2
    c.add_gate(GateName::BitFlipNoise, {1}, {}, {}, {0.1});           // 3

    // The segment after the damping gate is [2, 4)
    std::map<std::vector<uint8_t>, int> realizations = c.generate_circuit_realizations(2, n_shots, 1, 2, 4);
    int total = 0;
    int n_flips = 0;
    for (auto const& p : realizations) {
        CU_ASSERT_EQUAL(p.first.size(), 2u);
        // The H gate has no noise, so its sample is always 0
        CU_ASSERT_EQUAL(p.first[0], 0);
        total += p.second;
        if (p.first[1] == 1) {
            n_flips += p.second;
        }
    }
    CU_ASSERT_EQUAL(total, n_shots);
    // We expect 10% flips from gate 3. If the range was wrong, we would see 50% from gate 0.
    double flip_fraction = static_cast<double>(n_flips) / n_shots;
    CU_ASSERT_TRUE(std::abs(flip_fraction - 0.1) < 0.01);

    // The range with threads gives the same structure
    realizations = c.generate_circuit_realizations(2, n_shots, 8, 2, 4);
    total = 0;
    for (auto const& p : realizations) {
        CU_ASSERT_EQUAL(p.first.size(), 2u);
        total += p.second;
    }
    CU_ASSERT_EQUAL(total, n_shots);

    // An empty range gives one empty realization with all the shots
    realizations = c.generate_circuit_realizations(2, n_shots, 1, 1, 1);
    CU_ASSERT_EQUAL(realizations.size(), 1u);
    if (realizations.size() == 1) {
        CU_ASSERT_EQUAL(realizations.begin()->first.size(), 0u);
        CU_ASSERT_EQUAL(realizations.begin()->second, n_shots);
    }

    // The default range is the full circuit
    realizations = c.generate_circuit_realizations(2, 100);
    for (auto const& p : realizations) {
        CU_ASSERT_EQUAL(p.first.size(), 4u);
    }

    // A start after the end is an error
    bool threw = false;
    try { c.generate_circuit_realizations(2, 100, 1, 3, 2); } catch (std::runtime_error const&) { threw = true; }
    CU_ASSERT_TRUE(threw);
}

/**
 * @brief Commutation on a gate range uses the gates of the range, not the first gates of the circuit.
 */
void test_segment_commutation() {
    int n_shots = 100000;
    // Two bit flips on the same qubit after the damping gate. Two flips are the same circuit as no flip.
    // The noiseless H gates at the start do not cancel, so a commuter that uses gates 0 and 1 merges nothing.
    QuantumCircuit<scalar_type> c {false, 0.0f, -1, true};
    c.add_gate(GateName::H, {0});                                 // 0
    c.add_gate(GateName::H, {0});                                 // 1
    c.add_gate(GateName::AmplitudeDamping, {0}, {}, {0.2});       // 2
    c.add_gate(GateName::BitFlipNoise, {0}, {}, {}, {0.5});           // 3
    c.add_gate(GateName::BitFlipNoise, {0}, {}, {}, {0.5});           // 4

    std::map<std::vector<uint8_t>, int> realizations = c.generate_circuit_realizations(1, n_shots, 1, 3, 5);
    // {0,0} and {1,1} merge into no flip. {0,1} and {1,0} merge into one flip.
    // If the commuter used gates 0 and 1, nothing would merge and we would get 4.
    CU_ASSERT_EQUAL(realizations.size(), 2u);
    int total = 0;
    for (auto const& p : realizations) {
        total += p.second;
    }
    CU_ASSERT_EQUAL(total, n_shots);

    // The same with threads
    realizations = c.generate_circuit_realizations(1, n_shots, 8, 3, 5);
    CU_ASSERT_EQUAL(realizations.size(), 2u);

    // A realization longer than the gates after gate_start is an error
    std::map<std::vector<uint8_t>, int> raw {{{0, 0, 0}, 1}};
    bool threw = false;
    try { CircuitCommuter<scalar_type> commuter {c.get_gates(), raw, 1, 1, 3}; } catch (std::runtime_error const&) { threw = true; }
    CU_ASSERT_TRUE(threw);
}

/**
 * @brief Initialize the test suite.
 */
static int init_suite() {
    return 0;
}

/**
 * @brief Cleanup after tests.
 */
static int clean_suite() {
    return 0;
}

/**
 * @brief Main function to run the CUnit test suite.
 */
int main(int argc, char** argv) {
    CU_pSuite pSuite = NULL;

    // Initialize CUnit test registry
    if (CUE_SUCCESS != CU_initialize_registry())
        return CU_get_error();

    // Add a test suite
    pSuite = CU_add_suite("Amplitude Damping Tests", init_suite, clean_suite);
    if (NULL == pSuite) {
        CU_cleanup_registry();
        return CU_get_error();
    }

    if ((NULL == CU_add_test(pSuite, "Test constructor", test_constructor)) ||
        (NULL == CU_add_test(pSuite, "Test branch probabilities", test_branch_probabilities)) ||
        (NULL == CU_add_test(pSuite, "Test apply branch on one qubit", test_apply_branch_single_qubit)) ||
        (NULL == CU_add_test(pSuite, "Test apply branch on two qubits", test_apply_branch_two_qubit)) ||
        (NULL == CU_add_test(pSuite, "Test invalid application", test_invalid_application)) ||
        (NULL == CU_add_test(pSuite, "Test split shots", test_split_shots)) ||
        (NULL == CU_add_test(pSuite, "Test add gate", test_add_gate)) ||
        (NULL == CU_add_test(pSuite, "Test unsupported paths throw", test_unsupported_paths_throw)) ||
        (NULL == CU_add_test(pSuite, "Test QASM loader skips noise after amp_damp", test_qasm_loader_skips_noise_after_amp_damp)) ||
        (NULL == CU_add_test(pSuite, "Test segment end", test_segment_end)) ||
        (NULL == CU_add_test(pSuite, "Test segment realizations", test_segment_realizations)) ||
        (NULL == CU_add_test(pSuite, "Test segment commutation", test_segment_commutation)) ||
        (NULL == CU_add_test(pSuite, "Test trie decay from one", test_trie_decay_from_one)) ||
        (NULL == CU_add_test(pSuite, "Test trie coherence", test_trie_coherence)) ||
        (NULL == CU_add_test(pSuite, "Test trie empty segment", test_trie_empty_segment)) ||
        (NULL == CU_add_test(pSuite, "Test trie damping first", test_trie_damping_first)) ||
        (NULL == CU_add_test(pSuite, "Test trie with bit flips", test_trie_with_bit_flips)) ||
        (NULL == CU_add_test(pSuite, "Test trie two qubits", test_trie_two_qubits))) {
        CU_cleanup_registry();
        return CU_get_error();
    }

    // Run all tests
    CU_basic_set_mode(CU_BRM_VERBOSE);
    CU_basic_run_tests();

    // Return non zero if any test failed, so that ctest reports the failure
    unsigned int n_failures = CU_get_number_of_failures();
    CU_cleanup_registry();
    return (n_failures > 0) ? 1 : CU_get_error();
}
