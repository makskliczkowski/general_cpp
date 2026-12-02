/******************************************************************************
 *
 *  @file src/maths/vector_statistics.h
 *  @brief Mean, variance, frequency map and combinations of std::vector samples.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @details Complements statistical.h, which works on Armadillo columns.
 *  Needs the Armadillo backend for the matrix-valued overloads.
 *
 *  @copyright (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <memory>
#include <numeric>
#include <unordered_map>
#include <vector>

#include "../algebra/backend_config.h"
#include "maths.h"

// -----------------------------------------------------------------------------

namespace Vectors
{
    // ######################### S T A T I S T I C A L #########################

    /**
    * @brief Calculates the mean of the vector, $\bar{x} = N^{-1} \sum_i x_i$. An empty vector gives 0.
    * @param _v vector to calculate the mean of
    * @returns mean from vector samples
    */
    template<typename _T, typename _B = std::allocator<_T>>
    [[nodiscard]] inline _T mean(const std::vector<_T, _B>& _v)
    {
        if (_v.empty())
        {
            return 0;
        }
        return std::reduce(_v.begin(), _v.end()) / static_cast<_T>(_v.size());
    }

    /**
    * @brief Calculates the elementwise mean of a vector of matrices. An empty vector gives a 1x1 zero matrix.
    * @param _v vector of matrices of equal shape
    * @returns elementwise mean matrix
    */
    template<typename _T, typename _B = std::allocator<_T>>
    [[nodiscard]] inline arma::Mat<_T> mean(const std::vector<arma::Mat<_T>, _B>& _v)
    {
        if (_v.empty())
        {
            return arma::Mat<_T>(1, 1, arma::fill::zeros);
        }
        arma::Mat<_T> _out = arma::Mat<_T>(_v[0].n_rows, _v[0].n_cols, arma::fill::zeros);
        for (uint i = 0; i < _v.size(); i++)
        {
            _out += _v[i];
        }
        return _out / _v.size();
    }

    // -------------------------------------------------------------------------

    /**
    * @brief Calculates the population variance of the vector, $\sigma^2 = N^{-1} \sum_i |x_i|^2 - |\bar{x}|^2$ (normalization $N$). An empty vector gives 0.
    * @param _v vector to calculate the variance of
    * @returns variance from vector samples
    */
    template<typename _T, typename _B = std::allocator<_T>>
    [[nodiscard]] inline _T var(const std::vector<_T, _B>& _v)
    {
        if (_v.empty())
        {
            return 0;
        }
        _T _mean        = Vectors::mean(_v);
        double _sqSum   = 0.0;
        for (const auto& _x : _v)
        {
            _sqSum += std::norm(_x);
        }
        return _sqSum / _v.size() - std::norm(_mean);
    }

    /**
    * @brief Calculates the variance of a vector of matrices with matrix products, $N^{-1} \sum_i M_i M_i - \bar{M} \bar{M}$.
    * @param _v vector of square matrices of equal shape
    * @returns the matrix-valued variance
    */
    template<typename _T, typename _B = std::allocator<_T>>
    [[nodiscard]] inline arma::Mat<_T> var(const std::vector<arma::Mat<_T>, _B>& _v)
    {
        if (_v.empty())
        {
            return arma::Mat<_T>(1, 1, arma::fill::zeros);
        }
        arma::Mat<_T> _out = arma::Mat<_T>(_v[0].n_rows, _v[0].n_cols, arma::fill::zeros);
        arma::Mat<_T> _mean= Vectors::mean<_T>(_v);
        for (uint i = 0; i < _v.size(); i++)
        {
            _out += _v[i] * _v[i];
        }
        return _out / _v.size() - _mean * _mean;
    }

    // -------------------------------------------------------------------------

    /**
    * @brief Calculates the population standard deviation of the vector, $\sigma = \sqrt{\sigma^2}$
    * @param _v vector to calculate the standard deviation of
    * @returns standard deviation from vector samples
    */
    template<typename _T, typename _B = std::allocator<_T>>
    [[nodiscard]] inline _T std(const std::vector<_T, _B>& _v)
    {
        return std::sqrt(Vectors::var(_v));
    }

    /**
    * @brief Calculates the elementwise square root of the matrix-valued variance.
    * @param _v vector of square matrices of equal shape
    * @returns the matrix of standard deviations
    */
    template<typename _T, typename _B = std::allocator<_T>>
    [[nodiscard]] inline arma::Mat<_T> std(const std::vector<arma::Mat<_T>, _B>& _v)
    {
        return arma::sqrt(Vectors::var(_v));
    }

    // -------------------------------------------------------------------------

    /**
    * @brief Create frequency map that allows one to see the repetition of elements in a vector
    * @param _container check this container
    * @param _cut remove number of occurences less (or equal) than this (if bigger than 0, of course)
    * @returns map from element to its number of occurrences
    */
    template<typename _T, typename _B = std::allocator<_T>>
    [[nodiscard]] inline std::unordered_map<_T, size_t> freq(const std::vector<_T, _B>& _container, uint _cut = 0)
    {
        std::unordered_map<_T, size_t> _freq;
        // go through elements
        for (auto& _elem : _container)
        {
            ++_freq[_elem];
        }

        // check if we cut something
        if (_cut > 0)
        {
            std::erase_if(_freq, [&](const auto& elem)
                {
                    auto const& [key, val] = elem;
                    return val <= _cut;
                });
        }
        return _freq;
    }

    /**
    * @brief Create frequency map of the elements rounded to the grid of Math::trunc
    * @param _container check this container
    * @param _cut remove number of occurences less (or equal) than this (if bigger than 0, of course)
    * @tparam _Trunc rounding precision $P$, the elements are rounded to multiples of $1 / (P + 1)$
    * @returns map from rounded element to its number of occurrences
    */
    template<uint _Trunc, typename _T, typename _B = std::allocator<_T>>
    [[nodiscard]] inline std::unordered_map<_T, size_t> freq(const std::vector<_T, _B>& _container, uint _cut = 0)
    {
        std::unordered_map<_T, size_t> _freq;
        // go through elements
        for (auto& _elem : _container)
        {
            ++_freq[Math::trunc<_T, _Trunc>(_elem)];
        }

        // check if we cut something
        if (_cut > 0)
        {
            std::erase_if(_freq, [&](const auto& elem)
                {
                    auto const& [key, val] = elem;
                    return val <= _cut;
                });
        }
        return _freq;
    }

    // -------------------------------------------------------------------------

    /**
    * @brief Creates all $\binom{N}{k}$ combinations of $k$ elements of a given vector, in the order of the bitmask permutations.
    * @param _iterable vector to create combinations from, $N$ elements
    * @param _num number of elements in one combination, $k$
    * @returns set of combinations in a form of a vector of vectors
    */
    template<typename _T, typename _A = std::allocator<_T>>
    [[nodiscard]] inline std::vector<std::vector<_T, _A>> combinations(const std::vector<_T, _A>& _iterable, size_t _num)
    {
        std::vector<std::vector<_T, _A>> _combinations;
        // get size of the iterable
        size_t N = _iterable.size();
        std::vector<bool> bitmask(_num, true);      // Initialize bitmask
        bitmask.resize(N, 0);                       // N-K trailing 0's

        // Helper function to generate combinations
        auto generateCombination = [&]()
            {
                std::vector<_T, _A> _inner;
                for (size_t i = 0; i < N; ++i)
                {
                    if (bitmask[i])
                    {
                        _inner.push_back(_iterable[i]);
                    }
                }
                _combinations.push_back(std::move(_inner));
            };

        // Generate combinations using bitmask
        do
        {
            generateCombination();
        } while (std::prev_permutation(bitmask.begin(), bitmask.end()));

        return _combinations;
    }
};

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
