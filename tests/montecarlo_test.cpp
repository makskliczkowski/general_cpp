/******************************************************************************
 *
 *  @file tests/montecarlo_test.cpp
 *  @brief Checks three statistics and sampling helpers.
 *
 *  1. MonteCarloSolver::resetRandom. After a reset with seed s, the draws must equal the draws of a
 *     fresh randomGen(s), also when the solver already owns a generator. A different seed must differ.
 *  2. MonteCarlo::blockmean for std::vector. Reference: the hand computed block means of {1,...,6}
 *     with block size 2, {1.5, 3.5, 5.5}, with mean 3.5 and sample standard deviation 2, and the
 *     arma overload of blockmean on the same data.
 *  3. Vectors::var for a vector of square matrices. Reference: N^-1 sum_i M_i M_i - mean^2 built
 *     by hand with arma. A one element input must give the zero matrix of the element shape.
 *  4. Vectors::var for complex numbers. Reference: N^-1 sum_i |x_i|^2 - |mean|^2 by hand.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#include "maths/montecarlo.hpp"
#include "maths/montecarlo_blocks.hpp"
#include "maths/random.h"
#include "maths/vector_statistics.h"

#include <cmath>
#include <complex>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace
{
    using Base_t = MonteCarlo::MonteCarloSolver<double, double, arma::Col<double>>;

    // minimal solver that only exposes the random generator
    class DummySolver : public Base_t
    {
    public:
        double draw() const
        {
            return this->getRandomVal();
        }
    protected:
        void setInfo() override
        {
        }
        void init() override
        {
        }
    public:
        void setRandomState(bool) override
        {
        }
        bool trainStop(size_t, const MonteCarlo::MCS_train_t&, double, double, bool) override
        {
            return true;
        }
        bool trainStep(size_t, Container_t&, Container_t&, Container_t&, const MonteCarlo::MCS_train_t&, const bool, const bool, Timer*) override
        {
            return true;
        }
        Container_pair_t train(const MonteCarlo::MCS_train_t&, bool, bool, clk::time_point, uint) override { return {}; }
        void setRandomFlipNum(uint) override
        {
        }
        Config_t getLastConfig() const override                                     { return {}; }
        size_t getConfigSize() const override
        {
            return 0;
        }
        void setConfig(const Config_t&) override
        {
        }
        void swapConfig(MC_t_p) override
        {
        }
        void reset(size_t) override
        {
        }
        MC_t_p clone() const override
        {
            return nullptr;
        }
        void clone(MC_t_p) override
        {
        }
    };

    void require(bool condition, const char* message)
    {
        if(!condition)
        {
            throw std::runtime_error(message);
        }
    }

    void require_near(double actual, double expected, double tolerance, const char* message)
    {
        if(std::abs(actual - expected) > tolerance)
        {
            throw std::runtime_error(message);
        }
    }

} // namespace

int main()
{
    try
    {
        // 1. reseeding
        DummySolver a;
        DummySolver b;
        a.resetRandom(11);                  // creates the generator
        b.resetRandom(5);
        a.resetRandom(7);                   // generator exists: must be reseeded
        b.resetRandom(7);
        randomGen fresh(7);
        for(int i = 0; i < 4; ++i)
        {
            const double x = a.draw();
            require(x == b.draw(), "same seed, same draws");
            require(x == fresh.random<double>(), "reset equals a fresh generator");
        }
        b.resetRandom(8);
        require(a.draw() != b.draw(), "different seed, different draws");

        // 2. block mean
        const std::vector<double> v { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0 };
        double                    mean = 0.0;
        double                    sd   = 0.0;
        MonteCarlo::blockmean(v, 2, &mean, &sd);
        require_near(mean, 3.5, 1.0e-14, "vector blockmean mean");
        require_near(sd, 2.0, 1.0e-14, "vector blockmean standard deviation");
        double mean_a = 0.0;
        double sd_a   = 0.0;
        MonteCarlo::blockmean(arma::Col<double>(v), 2, &mean_a, &sd_a);
        require_near(mean, mean_a, 1.0e-14, "vector and arma blockmean mean agree");
        require_near(sd, sd_a, 1.0e-14, "vector and arma blockmean standard deviation agree");

        // 3. variance of matrices
        const arma::mat M1 = { { 1.0, 2.0 }, { 3.0, 4.0 } };
        const arma::mat M2 = { { 0.0, -1.0 }, { 2.0, 5.0 } };
        const arma::mat M3 = { { 2.0, 0.5 }, { -1.0, 1.0 } };
        const arma::mat mean_m  = (M1 + M2 + M3) / 3.0;
        const arma::mat expected= (M1 * M1 + M2 * M2 + M3 * M3) / 3.0 - mean_m * mean_m;
        const arma::mat got     = Vectors::var(std::vector<arma::mat> { M1, M2, M3 });
        require(got.n_rows == 2 && got.n_cols == 2, "variance shape");
        require(arma::norm(got - expected, "inf") < 1.0e-12, "matrix variance");
        const arma::mat single  = Vectors::var(std::vector<arma::mat> { M1 });
        require(single.n_rows == 2 && single.n_cols == 2 && arma::norm(single, "inf") < 1.0e-12, "one sample has zero variance");

        // 4. variance of complex numbers, x = {1+i, 1-i, 2i}: mean = (2+2i)/3, N^-1 sum |x|^2 = 8/3, |mean|^2 = 8/9
        const std::vector<std::complex<double>> z { { 1.0, 1.0 }, { 1.0, -1.0 }, { 0.0, 2.0 } };
        const std::complex<double> var_z = Vectors::var(z);
        require_near(var_z.real(), 16.0 / 9.0, 1.0e-14, "complex variance");
        require_near(var_z.imag(), 0.0, 1.0e-14, "complex variance is real");
    }
    catch(const std::exception& e)
    {
        std::cerr << "FAILED: " << e.what() << std::endl;
        return 1;
    }
    std::cout << "montecarlo tests passed" << std::endl;
    return 0;
}

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
