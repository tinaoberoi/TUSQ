#ifndef FAST_SIMULATOR_STATE_DEPENDENT_NOISE_HDR
#define FAST_SIMULATOR_STATE_DEPENDENT_NOISE_HDR

#include <vector>
#include <array>
#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

#include "gate.hpp"
#include "statevec.hpp"
#include "helper.hpp"

/**
 * @brief Base class for noise whose outcome probabilities depend on the statevector.
 * The noise in noise_model.hpp has fixed probabilities, so we can sample all realizations before the circuit pass.
 * This is not possible here. The probability of each branch (Kraus operator) is only known when we have the
 * statevector at the point of the gate.
 * Each branch applies a Kraus operator and then normalizes the statevector. The Kraus operators need not be
 * invertible, so this gate is always non-invertible. The circuit must snapshot the statevector to backtrack.
 * @tparam scalar_type The numeric type used for quantum operations.
 */
template <typename scalar_type>
class StateDependentNoise : public QuantumGate<scalar_type> {
    public:
    using QuantumGate<scalar_type>::QuantumGate;

    /**
     * @brief Gets the number of branches (Kraus operators) of the noise.
     * @return Number of branches.
     */
    virtual std::size_t get_num_branches() const = 0;

    /**
     * @brief Computes the probability of each branch for the current statevector.
     * The statevector must be on the GPU (in compute mode) and normalized.
     * @param vec The state vector.
     * @return Probability of each branch. The values add up to 1.
     */
    virtual std::vector<double> get_branch_probabilities(StateVector<scalar_type>& vec) const = 0;

    /**
     * @brief Applies the Kraus operator of one branch and normalizes the statevector.
     * @param vec The state vector.
     * @param branch_idx Index of the branch to apply.
     * @param branch_probability Probability of this branch, from get_branch_probabilities(). Must be > 0.
     * @return CUDA state vector application status.
     */
    virtual custatevecStatus_t apply_branch(StateVector<scalar_type>& vec, int32_t branch_idx, double branch_probability) const = 0;

    /**
     * @brief Applies one branch of the noise to a state vector.
     * This computes the branch probabilities again. If you already have them, call apply_branch() directly.
     * @param vec The state vector.
     * @param sample Index of the branch to apply (default: 0).
     * @param apply_inverse Must be false. This gate has no inverse.
     * @return CUDA state vector application status.
     */
    custatevecStatus_t apply_gate(StateVector<scalar_type>& vec, int32_t sample = 0, bool apply_inverse = false) const override {
        if (apply_inverse) {
            throw std::runtime_error("State dependent noise is not invertible, restore the statevector from a snapshot instead");
        }
        std::vector<double> branch_probabilities = get_branch_probabilities(vec);
        return apply_branch(vec, sample, branch_probabilities.at(sample));
    }

    /**
     * @brief State dependent noise is never invertible.
     * @return false
     */
    bool is_invertible() const override {
        return false;
    }

    /**
     * @brief Splits a number of shots between the branches.
     * Each shot picks a branch independently, so the counts follow a multinomial distribution.
     * We sample it as a chain of binomials: branch i gets Binomial(remaining shots, p_i / remaining probability).
     * Do not round n_shots * p_i, this removes the randomness of the split.
     * @param n_shots Number of shots to split.
     * @param branch_probabilities Probability of each branch, from get_branch_probabilities().
     * @return Number of shots for each branch. The values add up to n_shots.
     */
    std::vector<int> split_shots(int n_shots, std::vector<double> const& branch_probabilities) const {
        std::vector<int> branch_shots(branch_probabilities.size(), 0);
        int remaining_shots = n_shots;
        double remaining_probability = 1.0;
        for (std::size_t i = 0; i < branch_probabilities.size(); i++) {
            // The last branch gets all the shots that are left, so that the counts always add up to n_shots
            if (i == branch_probabilities.size() - 1) {
                branch_shots[i] = remaining_shots;
                break;
            }
            double p = 0.0;
            if (remaining_probability > 0.0) {
                p = std::clamp(branch_probabilities[i] / remaining_probability, 0.0, 1.0);
            }
            std::binomial_distribution<int> dist(remaining_shots, p);
            branch_shots[i] = dist(get_rng());
            remaining_shots -= branch_shots[i];
            remaining_probability -= branch_probabilities[i];
        }
        return branch_shots;
    }
};

/**
 * @brief A gate that applies one Kraus operator of a state dependent noise.
 * We apply the operator through the QuantumGate class of the computation backend,
 * so the noise does not depend on the backend. The matrix need not be unitary, so the gate is not invertible.
 * @tparam scalar_type The numeric type used for quantum operations.
 */
template <typename scalar_type>
class KrausOperatorGate : public QuantumGate<scalar_type> {
    public:
    /**
     * @brief Constructs a Kraus operator gate.
     * @param target_qubit_indices Indices of target qubits.
     * @param mat Row major matrix of the Kraus operator.
     * @param noise_gate_id Gate ID of the noise that this operator belongs to.
     */
    KrausOperatorGate(std::vector<int32_t> const& target_qubit_indices,
        QuantumMatrix<scalar_type> const& mat,
        GateName noise_gate_id) : QuantumGate<scalar_type>({}, target_qubit_indices, {}, {1.0f}) {
        this->gate_id = static_cast<uint8_t>(noise_gate_id);
        // The base constructor does not set the workspace. apply_gate_impl() allocates one only if it is nullptr.
        this->extra_workspace = nullptr;
        this->extra_workspace_size_bytes = 0;
        this->set_matrix(mat);
    }

    /**
     * @brief A Kraus operator need not be invertible.
     * @return false
     */
    bool is_invertible() const override {
        return false;
    }
};

/**
 * @brief Class representing single qubit amplitude damping noise.
 * The noise has two Kraus operators:
 *      K0 = [[1, 0], [0, sqrt(1 - gamma)]]     (no decay)
 *      K1 = [[0, sqrt(gamma)], [0, 0]]         (decay from |1> to |0>)
 * The probability of a decay is gamma * P(qubit = 1), so it depends on the statevector.
 * Note that K0 also changes the statevector. The no decay branch is not the identity.
 * @tparam scalar_type The numeric type used for quantum operations.
 */
template <typename scalar_type>
class AmplitudeDampingNoise : public StateDependentNoise<scalar_type> {
    public:
    /**
     * @brief Constructs an amplitude damping noise gate.
     * @param control_qubit_indices Indices of control qubits. Must be empty.
     * @param target_qubit_indices Indices of target qubits. Must have exactly one qubit.
     * @param params Parameters for noise. params[0] is gamma, the decay probability of |1>, in [0, 1].
     * @param prob Not used. The branch probabilities come from the statevector.
     */
    AmplitudeDampingNoise(std::vector<int32_t> const& control_qubit_indices = {},
        std::vector<int32_t> const& target_qubit_indices = {},
        std::vector<double> const& params = {},
        std::vector<double> const& prob = {1.0f}) : StateDependentNoise<scalar_type>(control_qubit_indices, target_qubit_indices, params) {
        this->gate_id = static_cast<uint8_t>(GateName::AmplitudeDamping);
        if (!control_qubit_indices.empty()) {
            throw std::runtime_error("Amplitude damping noise does not support control qubits");
        }
        if (target_qubit_indices.size() != 1) {
            throw std::runtime_error("Amplitude damping noise acts on exactly one target qubit");
        }
        if (params.size() != 1) {
            throw std::runtime_error("Amplitude damping noise needs exactly one parameter, gamma");
        }
        gamma = params[0];
        if (gamma < 0.0 || gamma > 1.0) {
            throw std::runtime_error("Gamma for amplitude damping noise must be in [0, 1]");
        }
        // We keep a single fixed realization, so that ER tracking always samples index 0 for this gate.
        // The real branch is chosen at the time of the circuit pass, from the statevector.
        this->probability = {1.0};
    }

    /**
     * @brief Gets the number of branches. Amplitude damping has two (K0 and K1).
     * @return 2
     */
    std::size_t get_num_branches() const override {
        return 2;
    }

    /**
     * @brief Computes the probability of no decay (K0) and decay (K1) for the current statevector.
     * @param vec The state vector, on the GPU. The backend computes the probabilities of the qubit.
     * @return {1 - gamma * P(qubit = 1), gamma * P(qubit = 1)}
     */
    std::vector<double> get_branch_probabilities(StateVector<scalar_type>& vec) const override {
        std::array<double, 2> abs2sums = vec.get_qubit_abs2sums(this->target_qubit_indices[0]);
        // Divide by the norm, so that small rounding errors in the statevector do not change the probability
        double p_one = abs2sums[1] / (abs2sums[0] + abs2sums[1]);
        double p_decay = gamma * p_one;
        return {1.0 - p_decay, p_decay};
    }

    /**
     * @brief Applies K0 or K1 and normalizes the statevector.
     * We divide the Kraus matrix by sqrt(branch_probability), so one matrix application does both steps.
     * The matrix depends on the branch probability, so we make a new KrausOperatorGate for each call.
     * Then a backend that keeps a copy of the matrix (for example on the GPU) cannot use an old matrix.
     * @param vec The state vector, on the GPU.
     * @param branch_idx 0 for no decay (K0), 1 for decay (K1).
     * @param branch_probability Probability of this branch. Must be > 0.
     * @return CUDA state vector application status.
     */
    custatevecStatus_t apply_branch(StateVector<scalar_type>& vec, int32_t branch_idx, double branch_probability) const override {
        if (branch_probability <= 0.0) {
            throw std::runtime_error("Cannot apply an amplitude damping branch with zero probability");
        }
        double scale = 1.0 / std::sqrt(branch_probability);
        if (branch_idx == 0) {
            QuantumMatrix<scalar_type> k0 = {{scale, 0.}, {0., 0.}, {0., 0.}, {std::sqrt(1.0 - gamma) * scale, 0.}};
            KrausOperatorGate<scalar_type> k0_gate {this->target_qubit_indices, k0, GateName::AmplitudeDamping};
            return k0_gate.apply_gate(vec);
        } else if (branch_idx == 1) {
            QuantumMatrix<scalar_type> k1 = {{0., 0.}, {std::sqrt(gamma) * scale, 0.}, {0., 0.}, {0., 0.}};
            KrausOperatorGate<scalar_type> k1_gate {this->target_qubit_indices, k1, GateName::AmplitudeDamping};
            return k1_gate.apply_gate(vec);
        } else {
            throw std::runtime_error("Amplitude damping noise only has branches 0 and 1");
        }
    }

    /**
     * @brief Gets gamma, the decay probability of |1>.
     * @return gamma
     */
    double get_gamma() const {
        return gamma;
    }

    private:
        double gamma;                                   // Decay probability of |1>
};

/**
 * @brief Amplitude damping with fixed branch probabilities, for timing tests only.
 * This gate applies the same Kraus operators as AmplitudeDampingNoise, in the same way. But the probability of a decay
 * is a fixed value from the user, and not gamma * P(qubit = 1) from the statevector. So ER tracking samples the
 * branches before the circuit pass, and the circuit uses the normal trie path for non-invertible gates.
 * Use it to compare the cost of state dependent noise with the cost of a non-invertible gate with the same operators.
 * The result is correct only if the fixed probability is equal to gamma * P(qubit = 1) at the gate, for each
 * realization. Otherwise the branch probabilities are wrong, and the statevector is not normalized after the gate.
 * @tparam scalar_type The numeric type used for quantum operations.
 */
template <typename scalar_type>
class FixedProbabilityAmplitudeDamping : public QuantumGate<scalar_type> {
    public:
    /**
     * @brief Constructs a fixed probability amplitude damping gate.
     * @param control_qubit_indices Indices of control qubits. Must be empty.
     * @param target_qubit_indices Indices of target qubits. Must have exactly one qubit.
     * @param params Parameters for noise. params[0] is gamma, the decay probability of |1>, in [0, 1].
     * @param prob prob[0] is the fixed probability of a decay, in [0, 1].
     */
    FixedProbabilityAmplitudeDamping(std::vector<int32_t> const& control_qubit_indices = {},
        std::vector<int32_t> const& target_qubit_indices = {},
        std::vector<double> const& params = {},
        std::vector<double> const& prob = {0.0f}) : QuantumGate<scalar_type>(control_qubit_indices, target_qubit_indices, params) {
        this->gate_id = static_cast<uint8_t>(GateName::FixedProbabilityAmplitudeDamping);
        if (!control_qubit_indices.empty()) {
            throw std::runtime_error("Fixed probability amplitude damping does not support control qubits");
        }
        if (target_qubit_indices.size() != 1) {
            throw std::runtime_error("Fixed probability amplitude damping acts on exactly one target qubit");
        }
        if (params.size() != 1) {
            throw std::runtime_error("Fixed probability amplitude damping needs exactly one parameter, gamma");
        }
        if (prob.size() != 1) {
            throw std::runtime_error("Fixed probability amplitude damping needs exactly one probability, the decay probability");
        }
        gamma = params[0];
        double p_decay = prob[0];
        if (gamma < 0.0 || gamma > 1.0 || p_decay < 0.0 || p_decay > 1.0) {
            throw std::runtime_error("Gamma and the decay probability must be in [0, 1]");
        }
        this->probability = {1.0 - p_decay, p_decay};
    }

    /**
     * @brief Sets the number of possible realizations from the fixed probabilities.
     * @param vec The state vector. Not used.
     */
    void init_gate(StateVector<scalar_type> const& vec) override {
        this->possibilities = this->probability.size();
        return;
    }

    /**
     * @brief Applies K0 or K1, divided by sqrt of the fixed branch probability.
     * We make a new KrausOperatorGate for each call, the same as AmplitudeDampingNoise::apply_branch(),
     * so that the cost of each application is the same for both gates.
     * @param vec The state vector, on the GPU.
     * @param sample 0 for no decay (K0), 1 for decay (K1).
     * @param apply_inverse Must be false. The gate is not invertible.
     * @return CUDA state vector application status.
     */
    custatevecStatus_t apply_gate(StateVector<scalar_type>& vec, int32_t sample = 0, bool apply_inverse = false) const override {
        if (apply_inverse) {
            throw std::runtime_error("Fixed probability amplitude damping is not invertible, restore the statevector from a snapshot instead");
        }
        double branch_probability = this->probability.at(sample);
        if (branch_probability <= 0.0) {
            throw std::runtime_error("Cannot apply an amplitude damping branch with zero probability");
        }
        double scale = 1.0 / std::sqrt(branch_probability);
        if (sample == 0) {
            QuantumMatrix<scalar_type> k0 = {{scale, 0.}, {0., 0.}, {0., 0.}, {std::sqrt(1.0 - gamma) * scale, 0.}};
            KrausOperatorGate<scalar_type> k0_gate {this->target_qubit_indices, k0, GateName::FixedProbabilityAmplitudeDamping};
            return k0_gate.apply_gate(vec);
        } else {
            QuantumMatrix<scalar_type> k1 = {{0., 0.}, {std::sqrt(gamma) * scale, 0.}, {0., 0.}, {0., 0.}};
            KrausOperatorGate<scalar_type> k1_gate {this->target_qubit_indices, k1, GateName::FixedProbabilityAmplitudeDamping};
            return k1_gate.apply_gate(vec);
        }
    }

    /**
     * @brief This gate is not invertible.
     * @return false
     */
    bool is_invertible() const override {
        return false;
    }

    private:
        double gamma;                                   // Decay probability of |1>
};

#endif // FAST_SIMULATOR_STATE_DEPENDENT_NOISE_HDR
