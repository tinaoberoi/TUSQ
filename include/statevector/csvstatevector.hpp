#ifndef FAST_SIMULATOR_CSVSTATEVECTOR_HDR
#define FAST_SIMULATOR_CSVSTATEVECTOR_HDR

#include "statevector/base.hpp"

template <typename scalar_type>
class CSVStateVector : public BaseStateVector<scalar_type> {
    public:
        using BaseStateVector<scalar_type>::BaseStateVector;

        /**
         * @brief Get the squared norm of the part of the statevector where a qubit is 0, and where it is 1.
         * The statevector must be on the GPU (in compute mode). It need not be normalized.
         * @param qubit Index of the qubit.
         * @returns {sum of |amplitude|^2 where the qubit is 0, sum of |amplitude|^2 where the qubit is 1}
         */
        std::array<double, 2> get_qubit_abs2sums(int32_t qubit) override {
            std::array<double, 2> abs2sums {0.0, 0.0};
            #ifdef __NVCC__
                HANDLE_ERROR( custatevecAbs2SumOnZBasis(
                this->get_sv_handle(),          // SV Handle
                this->get_sv_values(),          // SV Values
                CUDA_C_64F,                     // Computation data type
                this->get_n_qubits(),           // Number of Qubits
                &abs2sums[0],                   // Sum of |amplitude|^2 where the qubit is 0
                &abs2sums[1],                   // Sum of |amplitude|^2 where the qubit is 1
                &qubit,                         // Pointer to basis bits
                1                               // Number of basis bits
                ));
            #else
                throw std::runtime_error("FATAL: We don't support running the library without nvcc");
            #endif // __NVCC__
            return abs2sums;
        }

    protected:
};

#endif // FAST_SIMULATOR_CSVSTATEVECTOR_HDR