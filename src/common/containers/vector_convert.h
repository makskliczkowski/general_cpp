/******************************************************************************
 *
 *  @file src/common/containers/vector_convert.h
 *  @brief Element-type conversion of std::vector (numeric and string parsing).
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *
 *  @copyright (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "../str.h"

// -----------------------------------------------------------------------------

namespace Vectors
{
    /**
    * @brief Convert vector of one type to another. Namely, it's
    * a conversion betweeb types that can be constructed from each other, like int to double, or string to double.
    * @param _v vector to convert
    * @returns converted vector
    */
    template <typename _T, typename _T2 = double>
    inline v_1d<_T> convert(const v_1d<_T2>& _v)
    {
        v_1d<_T> _out;
        _out.resize(_v.size());
        std::transform(_v.begin(), _v.end(), _out.begin(), [](const _T& _elem) { return static_cast<_T2>(_elem); });
        return _out;
    }

    template <typename _T>
    inline v_1d<_T> convert(const v_1d<_T>& _v)
    {
        return _v;
    }

    /**
     * @brief Convert a vector of strings to a vector of a specified type by parsing the strings.
     * @tparam _T The target type to convert the strings to. This type must be constructible from a string, such as int, double, etc.
     * @param _v The vector of strings to convert.
     * @return A vector of type _T containing the converted values from the input vector of strings.
     * @throws std::runtime_error If any string in the input vector cannot be converted to the target type _T, an exception is thrown with an error message.
     * @note This function uses std::transform to apply the conversion to each element in the input vector. The conversion is
     * performed using a lambda function that calls std::stod (or similar functions for other types)
     */
    template <typename _T>
    inline v_1d<_T> convert(const v_1d<std::string>& _v)
    {
        v_1d<_T> _out;
        _out.resize(_v.size());
        try
        {
            std::transform(_v.begin(), _v.end(), _out.begin(), [](const std::string& _elem) { return static_cast<_T>(std::stod(_elem)); });
        }
        catch (std::exception& e)
        {
            std::cerr << e.what() << std::endl;
            throw std::runtime_error("WTF");
        }
        return _out;
    }

    template <>
    inline v_1d<size_t> convert(const v_1d<std::string>& _v)
    {
        v_1d<size_t> _out;
        _out.resize(_v.size());
        std::transform(_v.begin(), _v.end(), _out.begin(), [](const std::string& _elem) { return static_cast<size_t>(std::stoull(_elem)); });
        return _out;
    }
};

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
