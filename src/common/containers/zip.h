/******************************************************************************
 *
 *  @file src/common/containers/zip.h
 *  @brief Zip, unzip and tuple-sort helpers for containers.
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
#include <functional>
#include <iterator>
#include <tuple>
#include <type_traits>
#include <vector>

// -----------------------------------------------------------------------------

namespace Containers
{
    /**
    * @brief Zip containers toghether.
    * The decay_t performs the type conversions equivalent to the ones performed when passing function arguments by value. Formally:
    * - If T is "array of U" or reference to it, the member typedef type is U*.
    * - Otherwise, if T is a function type F or reference to one, the member typedef type is std::add_pointer<F>::type.
    * - Otherwise, the member typedef type is std::remove_cv<std::remove_reference<T>::type>::type.
    * - The behavior of a program that adds specializations for std::decay is undefined. \n*
    * decltype is useful when declaring types that are difficult or impossible to declare using standard notation, like lambda-related types or types that depend on template parameters.
    * @param containers containers to zip
    */
    template<typename... Container>
    auto zip(Container&... containers) noexcept
    {
        // perform a decay type on iterators
        using tuple_type            = std::tuple<std::decay_t<decltype(*std::begin(containers))>...>;
        std::size_t container_size  = std::min({ std::size(containers)... });

        // create a vector for the result
        std::vector<tuple_type> result;
        result.reserve(container_size);

        // create a tuple of iterators
        auto iterators              = std::make_tuple(std::begin(containers)...);
        for (std::size_t i = 0; i < container_size; ++i)
        {
            std::apply([&result](auto&... it) { result.emplace_back(*it++...); }, iterators);
        }

        return result;
    }

    /**
     * @brief Unzip a vector of tuples into separate vectors.
     * @tparam Ts Types of the elements in the tuples.
     * @param zipped The vector of tuples to unzip.
     * @param containers The output vectors to store the unzipped elements.
     */
    template<typename... Ts, typename... Containers>
    void unzip(const std::vector<std::tuple<Ts...>>& zipped, Containers&... containers) {
        // Reserve space in the containers
        ((containers.reserve(zipped.size())), ...);

        // Unzip the elements into the containers
        for (const auto& tuple : zipped)
        {
            std::apply([&](auto&&... args)
                {
                    ((containers.push_back(args)), ...);
                },
                tuple);
        }
    }

    /**
     * @brief Sort a vector of tuples based on a specific element index and a custom comparison function.
     * @tparam _On The index of the tuple element to sort by.
     * @tparam Ts Types of the elements in the tuples.
     * @param zipped The vector of tuples to sort.
     * @param f The custom comparison function to determine the sorting order.
     * The comparison function should take two arguments of the type corresponding to the tuple element at index
     * _On and return a boolean indicating whether the first argument should come before the second in the sorted order.
     */
    template<unsigned int _On, typename... Ts>
    void sort(std::vector<std::tuple<Ts...>>& zipped,
              std::function<bool(typename std::remove_reference_t<typename std::tuple_element<_On, std::tuple<Ts...>>>::type,
                                 typename std::remove_reference_t<typename std::tuple_element<_On, std::tuple<Ts...>>>::type)> f)
    {
        std::sort(zipped.begin(), zipped.end(),
            [&](const auto& a, const auto& b)
            {
                //return std::get<_On>(a) < std::get<_On>(b);
                return f(std::get<_On>(a), std::get<_On>(b));
            });
    }
}; //! namespace Containers

// -----------------------------------------------------------------------------
// Type aliases for common container types
// -----------------------------------------------------------------------------

template<typename T>
struct is_vector : std::false_type {};
template<typename T>
struct is_vector<std::vector<T>> : std::true_type {};

// -----------------------------------------------------------------------------
//! EOF
// -----------------------------------------------------------------------------
