/******************************************************************************
 *
 *  @file src/common/containers/vector_math.h
 *  @brief Element-wise addition, subtraction and scaling of std::vector.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *
 *  @copyright (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

#include <cstddef>
#include <stdexcept>
#include <vector>

// -----------------------------------------------------------------------------

namespace Vectors
{
    // ######################### M A T H E M A T I C S #########################

    // ---------- ADD ----------

    /*
    * @brief Add two vectors together. Method is inplace.
    * @param _res first vector
    * @param _toAdd second vector
    */
    template <class _T, class _T2, class _A, class _A2>
    inline void add(std::vector<_T, _A>& _res, const std::vector<_T, _A2>& _toAdd)
    {
        if (_res.size() != _toAdd.size())
        {
            throw std::runtime_error("Size of vectors mismatch...");
        }
        for (std::size_t i = 0; i < _res.size(); ++i)
        {
            _res[i] += _toAdd[i];
        }
    };

    template <class _T, class _T2, class _A, class _A2>
    inline std::vector<_T, _A> add(const std::vector<_T>& _res, const std::vector<_T2, _A2>& _toAdd)
    {
        std::vector<_T, _A> _out;
        if (_res.size() != _toAdd.size())
        {
            throw std::runtime_error("Size of vectors mismatch...");
        }
        _out.resize(_res.size());
        for (std::size_t i = 0; i < _res.size(); ++i)
        {
            _out[i] = _toAdd[i] + _res[i];
        }
        return _out;
    };

    template <class _T, class _T2, class _A, class _A2>
    inline std::vector<_T> operator+(const std::vector<_T>& _res, const std::vector<_T2, _A2>& _toAdd)
    {
        return add(_res, _toAdd);
    }

    // ------- SUBSTRACT -------

    /*
    * @brief Substract two vectors together. Method is inplace.
    * @param _res first vector
    * @param _toAdd second vector
    */
    template <class _T>
    inline void sub(std::vector<_T>& _res, const std::vector<_T>& _toAdd)
    {
        if (_res.size() != _toAdd.size())
        {
            throw std::runtime_error("Size of vectors mismatch...");
        }
        for (std::size_t i = 0; i < _res.size(); ++i)
        {
            _res[i] -= _toAdd[i];
        }
    };

    template <class _T>
    inline std::vector<_T> sub(const std::vector<_T>& _res, const std::vector<_T>& _toAdd)
    {
        std::vector<_T> _out;
        if (_res.size() != _toAdd.size())
        {
            throw std::runtime_error("Size of vectors mismatch...");
        }
        _out.resize(_res.size());
        for (std::size_t i = 0; i < _res.size(); ++i)
        {
            _out[i] = _res[i] - _toAdd[i];
        }
        return _out;
    };

    template <class _T, class _T2, class _A, class _A2>
    inline std::vector<_T> operator-(const std::vector<_T>& _res, const std::vector<_T2, _A2>& _toAdd)
    {
        return sub(_res, _toAdd);
    }

    // ------- MULTIPLY --------

    /*
    * @brief Multiply two vectors by some value. Method is inplace.
    * @param _res first vector
    * @param _const value
    */
    template <class _T>
    inline void mul(std::vector<_T>& _res, _T _const)
    {
        for (auto i = 0; i < _res.size(); ++i)
        {
            _res[i] *= _const;
        }
    };

    template <class _T>
    inline std::vector<_T> mul(const std::vector<_T>& _res, _T _const)
    {
        std::vector<_T> _out;
        _out.resize(_res.size());
        for (auto i = 0; i < _res.size(); ++i)
        {
            _out[i] = _const * _res[i];
        }
        return _out;
    };

    template <class _T, class _T2, class _A, class _A2>
    inline std::vector<_T> operator*(const std::vector<_T>& _res, const std::vector<_T2, _A2>& _toAdd)
    {
        return mul(_res, _toAdd);
    }
};

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
