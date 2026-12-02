/******************************************************************************
 *
 *  @file src/common/containers/vector_arma.h
 *  @brief Copy of any iterable column-like container into a std::vector.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *
 *  @copyright (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

#include <vector>

// -----------------------------------------------------------------------------

namespace Vectors
{
    // ###################### F R O M   A R M A D I L L O ######################

    /*
    * @brief Transform container type to std::vector of the same subtype
    * @param _in container with a given type
    * @returns std::vector of a given type
    */
    template<template <class _Tin> class _T, class _Tin>
    inline std::vector<_Tin> colToVec(const _T<_Tin>& _in)
    {
        std::vector<_Tin> t_(_in.size());
        auto it = 0;
        for (const auto& _inner : _in)
        {
            t_[it++] = _inner;
        }
        return t_;
    }

    template<template <class _Tin> class _T, class _Tin>
    inline void colToVec(const _T<_Tin>& _in, std::vector<_Tin>& _out)
    {
        _out = std::vector<_Tin>(_in.size());
        auto it = 0;
        for (const auto& _inner : _in)
        {
            _out[it++] = _inner;
        }
    }
};

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
