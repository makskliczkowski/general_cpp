/******************************************************************************
 *
 *  @file src/maths/random.h
 *  @brief Random number generation with Xoshiro256++ engine.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

#include "./montecarlo.hpp"
#include "./maths.h"
#include "../third_party/xoshiro_pp.h"
#include <algorithm>
#include <complex>
#include <cstdint>
#include <iterator>
#include <random>
#include <ranges>
#include <string>
#include <vector>

// -------------------------------------------------------- RANDOM NUMBER CLASS --------------------------------------------------------

/**
* @class randomGen
* @brief A class for generating random numbers using the Xoshiro256PlusPlus engine.
*
* This class provides various methods to generate random numbers, including integers,
* floating-point numbers, and normally distributed numbers. It also includes methods
* for generating random vectors and matrices, as well as selecting random elements
* from a collection.
*
* @details
* The randomGen class uses the Xoshiro256PlusPlus engine for random number generation.
* It allows for seeding the engine with a specific value or using a random device to
* generate the seed. The engine state is derived from the seed with splitmix64 (seedInit),
* so one seed always gives one stream. The class provides several methods to generate random numbers
* within specified ranges, as well as methods to generate random vectors and matrices
* with specific properties.
*
* @note This class requires the XoshiroCpp library for the Xoshiro256PlusPlus engine.
*
* @example
* randomGen rng;
* auto randomValue = rng.random(0, 10);
* auto randomVector = rng.random(0, 10, 5);
* auto randomMatrix = rng.GOE<double>(3, 3);
*
* @see XoshiroCpp::Xoshiro256PlusPlus
*/
class randomGen
{
private:
    XoshiroCpp::Xoshiro256PlusPlus engine;
    std::uint64_t seed_ = 0;
public:

    explicit randomGen(std::uint64_t seed = std::random_device{}());
    ~randomGen() = default;
    // copy constructor
    randomGen(const randomGen& _n)              : engine(_n.engine), seed_(_n.seed_)
    {
    };
    // move constructor
    randomGen(randomGen&& _n) noexcept          : engine(std::move(_n.engine)), seed_(_n.seed_)
    {
    };
    // copy assignment
    auto operator=(const randomGen& _n)         -> randomGen&
    {
        this->engine = _n.engine;
        this->seed_ = _n.seed_;
        return *this;
    };
    // move assignment
    auto operator=(randomGen&& _n) noexcept     -> randomGen&
    {
        this->engine = std::move(_n.engine);
        this->seed_ = _n.seed_;
        return *this;
    };

    // #################### S E E D   I N I T I A L I Z E R ##################

    static auto seedInit(uint64_t n) -> uint64_t;

    // -----------------------------------------------------------------------

    auto newSeed(std::uint64_t seed)            -> void
    {
        this->engine = XoshiroCpp::Xoshiro256PlusPlus(randomGen::seedInit(seed));
        this->seed_ = seed;
    };
    [[nodiscard]] auto seed()                   const -> std::uint64_t
    {
        return this->seed_;
    }
    [[nodiscard]] auto eng()                const -> XoshiroCpp::Xoshiro256PlusPlus
    {
        return this->engine;
    }

    // ############### E X P L I C I T   S E E D I N G ###############
    // The default constructor seeds from std::random_device, i.e. a different
    // stream on every run. Use these named factories to make the intent
    // explicit at the call site.

    /// Reproducible stream: the same seed always yields the same sequence.
    [[nodiscard]] static randomGen reproducible(std::uint64_t seed)
    {
        return randomGen(seed);
    }
    /// Non-reproducible stream seeded from the OS entropy source.
    [[nodiscard]] static randomGen fromEntropy()
    {
        return randomGen(std::random_device{}());
    }

    /// Derive an independent, deterministic sub-stream from this generator's
    /// seed and a stream index. Same parent seed + index -> same sub-stream;
    /// different indices give well-separated streams (splitmix64 mixing).
    /// Use for reproducible parallel work: give each worker spawn(workerId).
    [[nodiscard]] randomGen spawn(std::uint64_t streamIndex) const
    {
        const std::uint64_t child = randomGen::seedInit(
            this->seed_ + 0x9e3779b97f4a7c15ULL * (streamIndex + 1));
        return randomGen(child);
    }
    // --------------------- WRAPPERS ON RANDOM FUNCTIONS ---------------------

    template <typename _T, typename _T2 = _T>
    auto random(_T _min = 0, _T2 _max = 1)      -> typename std::common_type<_T, _T2>::type;

    template <typename _T, typename _T2, template <class> typename _V>
    auto random(_T _mn, _T2 _mx, size_t _s)     -> _V<typename std::common_type<_T, _T2>::type>;

    template <typename _T, typename _T2 = _T>
    auto random(_T _mn, _T2 _mx, size_t _s)     -> std::vector<typename std::common_type<_T, _T2>::type>;

    // ---------------------

    template <typename _T, typename _T2 = _T>
    auto randomInt(_T _min, _T2 _max)           -> typename std::common_type<_T, _T2>::type;

    template <typename _T, typename _T2, template <class> typename _V>
    auto randomInt(_T _mn, _T2 _mx, size_t _s)  -> _V<typename std::common_type<_T, _T2>::type>;

    // ---------------------

    template<typename _T, typename _T2 = _T>
    auto randomNormal(_T _m = 0, _T2 _s = 1)    -> typename std::common_type<_T, _T2>::type;

    template <typename _T, typename _T2, template <class> typename _V>
    auto randomNormal(_T _m, _T2 _ss, size_t _s)-> _V<typename std::common_type<_T, _T2>::type>;

    template <typename T>
    auto xavier(T in, T out, float xav = 6)     -> T;

    template <typename T>
    auto kaiming(T in) -> T;

    template <typename T>
    auto bernoulli(T p) -> T;

    // #################### O T H E R   T Y P E S ####################

    template<class _V, typename _T>
    _V rvector(size_t _size, _T _disorder, _T _around);

    template <class _T>
    std::vector<_T> createRanVecStd(int _size, double _strength, _T _around = 0.0);

    template <class _T>
    COL<_T> createRanVec(int _size, double _strength, _T _around = 0.0);

    template<typename _T>
    arma::Col<_T> createRanState(uint _gamma);

    template<typename _T>
    std::vector<arma::Col<_T>> createRanState(uint _gamma, uint _realizations);

    // ####################### M A T R I C E S #######################

    template <typename _T>
    arma::Mat<_T> GOE(uint _x, uint _y);
    template <typename _T>
    arma::Mat<_T> GOE(uint _x)
    {
        return GOE<_T>(_x, _x);
    };
    template <typename _T>
    arma::Mat<_T> GUE(uint _x, uint _y);
    template <typename _T>
    arma::Mat<_T> GUE(uint _x)
    {
        return GUE<_T>(_x, _x);
    };
    template <typename _T>
    arma::Mat<_T> CUE(uint _x, uint _y);
    template <typename _T>
    arma::Mat<_T> CUE(uint _x)
    {
        return CUE<_T>(_x, _x);
    };

    // ####################### E L E M E N T S #######################

    template<typename _T, typename _A = std::allocator<_T>>
    std::vector<_T, _A> choice(const std::vector<_T, _A>& _iterable, size_t _num);

    template<class _T>
    _T choice(_T begin, _T end, size_t _num);

};

// ######################################################################################################################

// ######################################################################################################################

inline randomGen::randomGen(std::uint64_t seed)
{
    // newSeed sets both the engine and seed_. The global C srand() is
    // deliberately not touched: a library must not reseed the process-wide
    // rand() state as a side effect of constructing its own generator.
    this->newSeed(seed);
}

// ----------------------------------------------------------------------------------------------------------------------

/**
* @brief Mixes a 64-bit seed into an engine seed with the splitmix64 finalizer.
* @param n 64bit unsigned integer
* @returns new seed for the Xoshiro256++ engine
*/
inline uint64_t randomGen::seedInit(uint64_t n)
{
    uint64_t z  = (n += 0x9e3779b97f4a7c15);
    z           = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9;
    z           = (z ^ (z >> 27)) * 0x94d049bb133111eb;
    return z ^ (z >> 31);
}

// %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
// %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
// %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

/**
* @brief Creates a uniform random variable, $x \sim U[\mathrm{min}, \mathrm{max})$.
* @details The vector overloads draw the elements in order with the same engine.
* @param _min minimum value
* @param _max maximum value
* @returns a uniform random variable
*/
template <typename _T, typename _T2>
inline typename std::common_type<_T, _T2>::type randomGen::random(_T _min, _T2 _max)
{
    using result_type = typename std::common_type<_T, _T2>::type;
    return std::uniform_real_distribution<result_type>(_min, _max)(this->engine);
}

template <typename _T, typename _T2, template <class> typename _V>
inline _V<typename std::common_type<_T, _T2>::type> randomGen::random(_T _mn, _T2 _mx, size_t _s)
{
    using result_type = typename std::common_type<_T, _T2>::type;
    _V<result_type> _out(_s);
    // generate random numbers
    std::generate(_out.begin(), _out.end(), [&]() { return std::uniform_real_distribution<result_type>(_mn, _mx)(this->engine); });
    return _out;
}

template <typename _T, typename _T2>
inline std::vector<typename std::common_type<_T, _T2>::type> randomGen::random(_T _mn, _T2 _mx, size_t _s)
{
    using result_type = typename std::common_type<_T, _T2>::type;
    std::vector<result_type> _out(_s);
    // generate random numbers
    std::generate(_out.begin(), _out.end(), [&]() { return std::uniform_real_distribution<result_type>(_mn, _mx)(this->engine); });
    return _out;
}

// ---------------------------------------------------------------------------------------------------------------------

/**
* @brief Creates a normal random variable, $x \sim \mathcal{N}(m, s^2)$.
* @param _m mean $m$
* @param _s standard deviation $s$
* @returns a normal random variable
*/
template <typename _T, typename _T2>
inline typename std::common_type<_T, _T2>::type randomGen::randomNormal(_T _m, _T2 _s)
{
    using result_type = typename std::common_type<_T, _T2>::type;
    return std::normal_distribution<result_type>(_m, _s)(this->engine);
}

template<typename _T, typename _T2, template <class> typename _V>
inline _V<typename std::common_type<_T, _T2>::type> randomGen::randomNormal(_T _m, _T2 _ss, size_t _s)
{
    using result_type = typename std::common_type<_T, _T2>::type;
    _V<result_type> _out(_s);

    // generate random numbers
    std::generate(_out.begin(), _out.end(), [&]() { return std::normal_distribution<result_type>(_m, _ss)(this->engine); });
    return _out;
}

// ---------------------------------------------------------------------------------------------------------------------

/**
* @brief Creates an integer random variable, uniform on $\{\mathrm{min}, \ldots, \mathrm{max}-1\}$.
* @param _min minimum value (included)
* @param _max maximum value (excluded)
* @returns an integer random variable
*/
template<typename _T, typename _T2>
inline typename std::common_type<_T, _T2>::type randomGen::randomInt(_T _min, _T2 _max)
{
    using result_type = typename std::common_type<_T, _T2>::type;
    return std::uniform_int_distribution<result_type>(_min, _max - 1)(this->engine);
}

template <typename _T, typename _T2, template <class> typename _V>
inline _V<typename std::common_type<_T, _T2>::type> randomGen::randomInt(_T _min, _T2 _max, size_t _size)
{
    using result_type = typename std::common_type<_T, _T2>::type;
    _V<result_type> _out(_size);
    // generate random numbers
    std::generate(_out.begin(), _out.end(), [&]() { return std::uniform_int_distribution<result_type>(_min, _max - 1)(this->engine); });
    return _out;
}

// ---------------------------------------------------------------------------------------------------------------------

/**
* @brief Creates a Xavier random variable, $x = u \sqrt{c / (n_\mathrm{in} + n_\mathrm{out})}$ with $u \sim U[-1, 1)$.
* @param in number of inputs
* @param out number of outputs
* @param xav factor $c$
* @link https://365datascience.com/tutorials/machine-learning-tutorials/what-is-xavier-initialization/
*/
template<typename T>
inline auto randomGen::xavier(T in, T out, float xav) -> T
{
    return std::uniform_real_distribution<T>(-1., +1.)(this->engine) * std::sqrt(xav / (in + out));
}

// ---------------------------------------------------------------------------------------------------------------------

/**
* @brief Creates a Kaiming random variable, $x = u \sqrt{6 / n_\mathrm{in}}$ with $u \sim U[-1, 1)$.
* @param in number of inputs
*/
template<typename T>
inline auto randomGen::kaiming(T in) -> T
{
    return std::uniform_real_distribution<T>(-1., +1.)(engine) * std::sqrt(6.0 / in);
}

// ---------------------------------------------------------------------------------------------------------------------

/**
* @brief Creates a bernoulli random variable
* @param p probability of success
* @returns a bernoulli random variable
*/
template<typename T>
inline T randomGen::bernoulli(T p)
{
    return std::bernoulli_distribution(p)(this->engine);
}

// %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
// %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
// %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

/**
* @brief Choose _num of elements out of some iterable, without repetition and in the original order.
* @param _iterable iterable to choose from
* @param _num number of elements
* @returns vector of choices
*/
template<typename _T, typename _A>
inline std::vector<_T, _A> randomGen::choice(const std::vector<_T, _A>& _iterable, size_t _num)
{
    std::vector<_T, _A> _out;
    std::ranges::sample(_iterable, std::back_inserter(_out), _num, this->engine);
    return _out;
}

// ----------------------------------------------------------------------------------------------------------------------

/**
* @brief Uses the Fisher-Yates shuffle to obtain the random choice out of a container.
* @url https://stackoverflow.com/questions/9345087/choose-m-elements-randomly-from-a-vector-containing-n-elements
* @param begin begining of the container
* @param end end of the container
* @param _num number of elements
* @returns iterator to the element
*/
template<class _T>
inline _T randomGen::choice(_T begin, _T end, size_t _num)
{
    size_t left = std::distance(begin, end);
    while (_num--)
    {
        _T r = begin;
        std::advance(r, std::uniform_int_distribution<size_t>(0, left - 1)(this->engine));
        std::swap(*begin, *r);
        ++begin;
        --left;
    }
    return begin;
}

// %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

template<class _V, typename _T>
inline _V randomGen::rvector(size_t _size, _T _disorder, _T _around)
{
    _V o(_size);
    for (auto i = 0; i < _size; ++i)
    {
        o[i] = _around + (this->random<double>() * 2.0 - 1.0) * _disorder;
    }
    return o;
}

/**
* @brief Creates a random vector based on disorder strength, $x_i = a + (2u_i - 1) W$ with $u_i \sim U[0, 1)$.
* @param _size size of the vector
* @param _strength strength of the disorder used, $W$
* @param _around value around which we create random coefficients, $a$
* @returns a random vector from (-_strength + _around) to (_strength + _around)
*/
template <class _T>
inline COL<_T> randomGen::createRanVec(int _size, double _strength, _T _around)
{
    COL<_T> o(_size);
    for (auto i = 0; i < _size; i++)
    {
        o(i) = _around + (this->random<double>() * 2.0 - 1.0) * _strength;
    }
    return o;
}

/**
* @brief Creates a random std::vector based on disorder strength, $x_i = a + (2u_i - 1) W$ with $u_i \sim U[0, 1)$.
* @param _size size of the vector
* @param _strength strength of the disorder used, $W$
* @param _around value around which we create random coefficients, $a$
* @returns a random vector from (-_strength + _around) to (_strength + _around)
*/
template <class _T>
inline std::vector<_T> randomGen::createRanVecStd(int _size, double _strength, _T _around)
{
    std::vector<_T> o(_size);
    for (auto i = 0; i < _size; i++)
    {
        o[i] = _around + (this->random<double>() * 2.0 - 1.0) * _strength;
    }
    return o;
}

// %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

/**
* @brief Create multiple realizations of random states of _gamma coefficients
* @param _gamma number of coefficients
* @param _realizations number of realizations of the random state
* @returns the states; a state with a single coefficient is $(1)$
*/
template<typename _T>
inline std::vector<arma::Col<_T>> randomGen::createRanState(uint _gamma, uint _realizations)
{
    std::vector<arma::Col<_T>> _HM = {};

    // go through gammas
    for (int j = 0; j < _realizations; ++j)
    {
        if (_gamma > 1)
        {
            _HM.push_back(createRanState<_T>(_gamma));
        }
        else
        {
            _HM.push_back({1.0});
        }
    }
    return _HM;
}

// ------------------------------------------------------------------------------------------------------------------

/**
* @brief Generates a random superposition of _gamma basis states, $|\psi\rangle = U |0\rangle$.
* @details $U$ is a CUE matrix, or a GOE matrix for the real type double. The result is not normalized in the GOE case.
* @param _gamma number of coefficients
* @returns the first column of $U$
*/
template<typename _T>
inline arma::Col<_T> randomGen::createRanState(uint _gamma)
{
    if (_gamma <= 1)
    {
        return arma::Col<_T>(1, arma::fill::eye);
    }
    arma::Col<_T> _state = this->CUE<_T>(_gamma, _gamma) * (arma::Col<_T>(_gamma, arma::fill::eye));
    return _state;
}

template<>
inline arma::Col<double> randomGen::createRanState(uint _gamma)
{
    if (_gamma <= 1)
    {
        return arma::Col<double>(1, arma::fill::eye);
    }
    arma::Col<double> _state = this->GOE<double>(_gamma, _gamma) * (arma::Col<double>(_gamma, arma::fill::eye));
    return _state;
}

// %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

/**
* @brief Creates a GOE matrix, $H = (A + A^T) / \sqrt{2}$.
* @details The upper triangle of $A$ (diagonal included) holds independent $\mathcal{N}(0, 1)$ entries and the rest is zero.
* The off-diagonal entries of $H$ have variance $1/2$ and the diagonal ones variance $2$.
* @param _x number of rows
* @param _y number of columns
*/
template <typename _T>
inline arma::Mat<_T> randomGen::GOE(uint _x, uint _y)
{
    arma::Mat<_T> A(_x, _y, arma::fill::zeros);

    for(uint i = 0; i < _x; ++i)
    {
        for(uint j = i; j < _y; ++j)
        {
            A(i, j) = algebra::cast<_T>(this->randomNormal(0.0, 1.0));
        }
    }

    return std::sqrt(0.5) * (A + A.t());
}

// %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

/**
* @brief Creates a GUE matrix, $H = (A + A^\dagger) / \sqrt{2}$ with a complex upper triangle $A$.
* @details The real and imaginary parts of the entries of $A$ on and above the diagonal are independent
* $\mathcal{N}(0, 1/4)$ (standard deviation $1/2$) and the rest is zero. The real type double gives a GOE matrix.
* @param _x number of rows
* @param _y number of columns
*/
template<typename _T>
inline arma::Mat<_T> randomGen::GUE(uint _x, uint _y)
{
    arma::Mat<_T> A(_x, _y, arma::fill::zeros);
    for(uint i = 0; i < _x; ++i)
    {
        for(uint j = i; j < _y; ++j)
        {
            A(i, j) = this->randomNormal(0.0, 0.5) + std::complex<double>(0, 1) * this->randomNormal(0.0, 0.5);
        }
    }

    return std::sqrt(0.5) * (A + A.t());
}

template<>
inline arma::Mat<double> randomGen::GUE(uint _x, uint _y)
{
    return this->GOE<double>(_x, _y);
}

// %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

/**
* @brief Creates a CUE matrix from the Q factor of a complex Ginibre matrix, $A = Q R$.
* @details The entries of $A$ are $\mathcal{N}(0, 1) + i\,\mathcal{N}(0, 1)$. The phases of the diagonal of $R$ are not
* corrected, so $Q$ is not exactly Haar distributed, see https://doi.org/10.48550/arXiv.math-ph/0609050.
* The real type double returns the real part of $Q$.
* @param _x number of rows
* @param _y number of columns
*/
template <typename _T>
inline arma::Mat<_T> randomGen::CUE(uint _x, uint _y)
{
    arma::Mat<std::complex<double>> A(_x, _y);
    for (uint j = 0; j < _y; ++j)
    {
        for (uint i = 0; i < _x; ++i)
        {
            A(i, j) = std::complex<double>(this->randomNormal(0.0, 1.0), this->randomNormal(0.0, 1.0));
        }
    }

    arma::Mat<std::complex<double>> Q;
    arma::Mat<std::complex<double>> R;
    arma::qr(Q, R, A);
    return Q;
}

template <>
inline arma::Mat<double> randomGen::CUE(uint _x, uint _y)
{
    arma::Mat<std::complex<double>> A(_x, _y);
    for (uint j = 0; j < _y; ++j)
    {
        for (uint i = 0; i < _x; ++i)
        {
            A(i, j) = std::complex<double>(this->randomNormal(0.0, 1.0), this->randomNormal(0.0, 1.0));
        }
    }

    arma::Mat<std::complex<double>> Q;
    arma::Mat<std::complex<double>> R;
    arma::qr(Q, R, A);
    return arma::real(Q);
}

// %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

namespace FileParser
{
    /**
    * @brief Appends the filename with the random number.
    * @param _f filename
    * @param _ran random generator
    * @return filename with the random number of format _f_R=XXX, with XXX in [0, 10000)
    */
    inline std::string appWRandom(std::string _f, randomGen& _ran)
    {
        return _f + "_R=" + STR(_ran.randomInt<int>(0, 10000));
    }
}

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
