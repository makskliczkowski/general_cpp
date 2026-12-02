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
#ifndef MATHS_VECTOR_STATISTICS_H
#define MATHS_VECTOR_STATISTICS_H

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

    /*
    * @brief Calculates the mean of the vector
    * @param _v vector to calculate the mean of
    * @returns mean from vector samples
    */
    template<typename _T, typename _B = std::allocator<_T>>
    inline _T mean(const std::vector<_T, _B>& _v)
    {
        if (_v.empty())
            return 0;
        return std::reduce(_v.begin(), _v.end()) / _v.size();
    }

    template<typename _T, typename _B = std::allocator<_T>>
    inline arma::Mat<_T> mean(const std::vector<arma::Mat<_T>, _B>& _v)
    {
        if (_v.empty())
            return arma::Mat<_T>(1, 1, arma::fill::zeros);
        arma::Mat<_T> _out = arma::Mat<_T>(_v[0].n_rows, _v[0].n_cols, arma::fill::zeros);
        for (uint i = 0; i < _v.size(); i++)
            _out += _v[i];
        return _out / _v.size();
    }

    // -------------------------------------------------------------------------

    /*
    * @brief Calculates the variance of the vector
    * @param _v vector to calculate the variance of
    * @returns variance from vector samples
    */
    template<typename _T, typename _B = std::allocator<_T>>
    inline _T var(const std::vector<_T, _B>& _v)
    {
        if (_v.empty())
            return 0;
        _T _mean        = Vectors::mean(_v);
        _T _sqSum       = std::inner_product(_v.begin(), _v.end(), _v.begin(), 0.0);
        return _sqSum / _v.size() - _mean * _mean;
    }

    template<typename _T, typename _B = std::allocator<_T>>
    inline arma::Mat<_T> var(const std::vector<arma::Mat<_T>, _B>& _v)
    {
        if (_v.empty())
            return arma::Mat<_T>(1, 1, arma::fill::zeros);
        arma::Mat<_T> _out = arma::Mat<_T>(_v[0].n_rows, _v[1].n_cols, arma::fill::zeros);
        arma::Mat<_T> _mean= Vectors::mean<_T>(_v);
        for (uint i = 0; i < _v.size(); i++)
            _out += _v[i] * _v[i];
        return _out / _v.size() - _mean * _mean;
    }

    // -------------------------------------------------------------------------

    /*
    * @brief Calculates the standard deviation of the vector
    * @param _v vector to calculate the standard deviation of
    * @returns standard deviation from vector samples
    */
    template<typename _T, typename _B = std::allocator<_T>>
    inline _T std(const std::vector<_T, _B>& _v)
    {
        return std::sqrt(Vectors::var(_v));
    }

    template<typename _T, typename _B = std::allocator<_T>>
    inline arma::Mat<_T> std(const std::vector<arma::Mat<_T>, _B>& _v)
    {
        return arma::sqrt(Vectors::var(_v));
    }

    // -------------------------------------------------------------------------

    /*
    * @brief Create frequency map that allows one to see the repetition of elements in a vector
    * @param _container check this container
    * @param _cut remove number of occurences less (or equal) than this (if bigger than 0, of course)
    */
    template<typename _T, typename _B = std::allocator<_T>>
    inline std::unordered_map<_T, size_t> freq(const std::vector<_T, _B>& _container, uint _cut = 0)
    {
        std::unordered_map<_T, size_t> _freq;
        // go through elements
        for (auto& _elem : _container)
            ++_freq[_elem];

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

    /*
    * @brief Create frequency map that allows one to see the repetition of elements in a vector
    * @param _container check this container
    * @param _cut remove number of occurences less (or equal) than this (if bigger than 0, of course)
    * @tparam _Trunc truncation value (truncates the number of specific bits to get the degeneracies)
    */
    template<uint _Trunc, typename _T, typename _B = std::allocator<_T>>
    inline std::unordered_map<_T, size_t> freq(const std::vector<_T, _B>& _container, uint _cut = 0)
    {
        std::unordered_map<_T, size_t> _freq;
        // go through elements
        for (auto& _elem : _container)
            ++_freq[Math::trunc<_T, _Trunc>(_elem)];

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

    /*
    * @brief Creates a set of combinations created from a given vector elements.
    * @param _iterable vector to create combinations from
    * @param _num number of combinations
    * @returns set of combinations in a form of a vector of vectors
    */
    template<typename _T, typename _A = std::allocator<_T>>
    inline std::vector<std::vector<_T, _A>> combinations(const std::vector<_T, _A>& _iterable, size_t _num)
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
                        _inner.push_back(_iterable[i]);
                }
                _combinations.push_back(std::move(_inner));
            };

        // Generate combinations using bitmask
        do {
            generateCombination();
        } while (std::prev_permutation(bitmask.begin(), bitmask.end()));

        return _combinations;
    }
};

#endif // !MATHS_VECTOR_STATISTICS_H
