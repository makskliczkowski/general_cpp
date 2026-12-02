/******************************************************************************
 *
 *  @file src/common/algorithms.h
 *  @brief Binary search on sorted containers.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <type_traits>

/**
 * @brief Default absolute tolerance for searching floating-point values.
 */
inline constexpr double kSearchTolerance = 1e-12;

/**
 * @brief Binary search on a sorted range of a container, returning the 0-based index.
 * @details Uses std::lower_bound. Floating-point elements match within `tolerance`,
 *          other element types match with operator==.
 * @tparam Container Sorted container with random access iterators.
 * @tparam T Type of the searched element.
 * @param arr The sorted container to search.
 * @param low Starting index of the search range.
 * @param high Ending index of the search range (inclusive).
 * @param elem The element to search for.
 * @param tolerance Absolute tolerance, used for floating-point elements only.
 * @return Index of the element if found, otherwise -1.
 */
template <typename Container, typename T>
[[nodiscard]] inline long long binarySearch(const Container& arr, std::size_t low, std::size_t high, const T& elem,
                                            double tolerance = kSearchTolerance)
{
    if(std::empty(arr) || low > high || high >= std::size(arr))
    {
        return -1;
    }

    auto first  = std::begin(arr) + low;
    auto last   = std::begin(arr) + high + 1;

    if constexpr(std::is_floating_point_v<T>)
    {
        auto it = std::lower_bound(first, last, elem - tolerance);
        if(it != last && std::abs(*it - elem) <= tolerance)
        {
            return std::distance(std::begin(arr), it);
        }
    }
    else
    {
        auto it = std::lower_bound(first, last, elem);
        if(it != last && *it == elem)
        {
            return std::distance(std::begin(arr), it);
        }
    }
    return -1;
}

/**
 * @brief Binary search on the entire sorted container.
 * @param arr The sorted container to search.
 * @param elem The element to search for.
 * @param tolerance Absolute tolerance, used for floating-point elements only.
 * @return Index of the element if found, otherwise -1.
 */
template <typename Container, typename T>
[[nodiscard]] inline long long binarySearch(const Container& arr, const T& elem, double tolerance = kSearchTolerance)
{
    if(std::empty(arr))
    {
        return -1;
    }
    return binarySearch(arr, 0, std::size(arr) - 1, elem, tolerance);
}

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
