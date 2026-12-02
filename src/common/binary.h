/******************************************************************************
 *
 *  @file src/common/binary.h
 *  @brief Bit-string helpers for basis states stored as integers or as site vectors.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @details Each operation is one generic template. Integer words use the
 *  word-level primitives of bit_ops.h. Containers (std::vector, std::array,
 *  arma::Col, ...) hold one site per element. Bit k counts from the right
 *  (least significant bit). Container versions use the spin convention:
 *  a site is +s or -s, and flipping a site changes its sign.
 *
 *  @copyright (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

#include <complex>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <type_traits>
#include <utility>

#include "bit_ops.h"

namespace Binary
{
    // #########################################################################
    // Concepts
    // #########################################################################

    /// Integer word that holds a bit string.
    template<typename T>
    concept BitWord = std::integral<T>;

    /// Site container: any type that is not an integer and has a size.
    template<typename T>
    concept SiteContainer = (!std::integral<T>) && (
        requires(const T& c) { c.size(); } ||
        requires(const T& c) { c.n_elem; } ||
        requires(const T& c) { std::size(c); });

    // #########################################################################
    // Container access helpers
    // #########################################################################

    /**
    * @brief Number of elements of a container (size(), n_elem or std::size).
    */
    template<typename Container>
    [[nodiscard]] constexpr std::size_t get_size(const Container& container)
    {
        if constexpr(requires { container.size(); })
        {
            return container.size();
        }
        else if constexpr(requires { container.n_elem; })
        {
            return container.n_elem;
        }
        else
        {
            return std::size(container);
        }
    }

    /**
    * @brief Element access through [], () or at().
    */
    template<typename Container>
    [[nodiscard]] constexpr decltype(auto) get_element(const Container& container, std::size_t index)
    {
        if constexpr(requires { container[index]; })
        {
            return container[index];
        }
        else if constexpr(requires { container(index); })
        {
            return container(index);
        }
        else
        {
            return container.at(index);
        }
    }

    /**
    * @brief Element assignment through [], () or at().
    */
    template<typename Container, typename Value>
    constexpr void set_element(Container& container, std::size_t index, Value&& val)
    {
        if constexpr(requires { container[index] = std::forward<Value>(val); })
        {
            container[index] = std::forward<Value>(val);
        }
        else if constexpr(requires { container(index) = std::forward<Value>(val); })
        {
            container(index) = std::forward<Value>(val);
        }
        else
        {
            container.at(index) = std::forward<Value>(val);
        }
    }

    // #########################################################################
    // Single-bit tests and flips
    // #########################################################################

    /**
    * @brief Whether a word is a positive power of two.
    */
    template<BitWord T>
    [[nodiscard]] constexpr bool isPowOf2(T x) noexcept
    {
        return x > 0 && std::has_single_bit(static_cast<uint64_t>(x));
    }

    /**
    * @brief Check the k-th bit of a word (k counts from the right).
    * @param n word
    * @param k bit index in [0, 63]
    * @param base local dimension: for base > 2 the k-th digit spans base / 2 bits and is returned as a number
    */
    template<BitWord T>
    [[nodiscard]] constexpr T checkBit(T n, int k, int base = 2) noexcept
    {
        if(base == 2)
        {
            return static_cast<T>((static_cast<uint64_t>(n) >> k) & 1u);
        }
        T val = 0;
        T exp = 1;
        for(int i = 0; i < base / 2; ++i)
        {
            val += checkBit(n, k + i) * exp;
            exp *= 2;
        }
        return val;
    }

    /**
    * @brief Check a site of a container: true when the element is positive.
    */
    template<SiteContainer C>
    [[nodiscard]] constexpr bool checkBit(const C& n, int k)
    {
        return get_element(n, k) > 0;
    }

    /**
    * @brief Flip the k-th bit of a word.
    */
    template<BitWord T>
    [[nodiscard]] constexpr T flip(T n, int k) noexcept
    {
        return static_cast<T>(static_cast<uint64_t>(n) ^ (uint64_t(1) << k));
    }

    /**
    * @brief Flip site k of a container in place (sign change).
    */
    template<SiteContainer C>
    constexpr void flip(C& n, int k)
    {
        set_element(n, k, get_element(n, k) * -1);
    }

    // #########################################################################
    // Flip all
    // #########################################################################

    /**
    * @brief Flip the lowest L bits of a word.
    */
    template<BitWord T>
    [[nodiscard]] constexpr T flipAll(T n, int L) noexcept
    {
        return static_cast<T>(static_cast<uint64_t>(n) ^ BitOps::low_mask_64(static_cast<std::size_t>(L)));
    }

    /**
    * @brief Flip every site of a container in place (sign change).
    */
    template<SiteContainer C>
    constexpr void flipAll(C& n)
    {
        const auto size = get_size(n);
        for(std::size_t i = 0; i < size; ++i)
        {
            set_element(n, i, get_element(n, i) * -1);
        }
    }

    // #########################################################################
    // Reversal and rotation
    // #########################################################################

    /**
    * @brief Reverse the lowest L bits of a word.
    * @param n word
    * @param L number of active bits (1 <= L <= 64)
    * @param base local dimension: the window width is L * (base / 2) bits
    */
    template<BitWord T>
    [[nodiscard]] constexpr T revBits(T n, int L, int base = 2) noexcept
    {
        return static_cast<T>(BitOps::reverse_bits_64(static_cast<uint64_t>(n), static_cast<std::size_t>(L * (base / 2))));
    }

    /**
    * @brief Reverse the order of the sites of a container in place.
    */
    template<SiteContainer C>
    constexpr void revBits(C& n)
    {
        const auto size = get_size(n);
        for(std::size_t i = 0; i < size / 2; ++i)
        {
            auto val1 = get_element(n, i);
            auto val2 = get_element(n, size - 1 - i);
            set_element(n, i, val2);
            set_element(n, size - 1 - i, val1);
        }
    }

    /**
    * @brief Rotate the lowest L bits of a word by one site toward higher bits.
    * @param base local dimension: the rotation shifts by base / 2 bits
    */
    template<BitWord T>
    [[nodiscard]] constexpr T rotateLeft(T n, int L, int base = 2) noexcept
    {
        return static_cast<T>(BitOps::rotate_left_64(static_cast<uint64_t>(n), static_cast<std::size_t>(L),
            static_cast<std::size_t>(base / 2)));
    }

    // #########################################################################
    // Word <-> site vector conversions
    // #########################################################################

    /**
    * @brief Write the digits of a word into a container (0/1 for base 2, digits otherwise).
    */
    template<BitWord T, typename Container>
    constexpr void intToBase(T idx, Container& vec, int base = 2)
    {
        if(base == 2)
        {
            const auto size = get_size(vec);
            for(std::size_t k = 0; k < size; ++k)
            {
                set_element(vec, k, checkBit(idx, static_cast<int>(k)));
            }
            return;
        }
        std::size_t iter = 0;
        while(idx)
        {
            set_element(vec, iter++, idx % base);
            idx /= base;
        }
    }

    /**
    * @brief Write a word into a container in the spin convention (+spin for a set bit, -spin otherwise).
    */
    template<BitWord T, typename Container>
    constexpr void intToBaseSpin(T idx, Container& vec, double spin = 1.0)
    {
        const auto size = get_size(vec);
        for(std::size_t k = 0; k < size; ++k)
        {
            set_element(vec, k, checkBit(idx, static_cast<int>(k)) ? spin : -spin);
        }
    }

    /**
    * @brief Build a word from a container of 0/1 digits (base 2) or digits (base > 2, most significant first).
    */
    template<BitWord T, typename Container>
    [[nodiscard]] constexpr T baseToInt(const Container& vec, int base = 2)
    {
        const auto size = get_size(vec);
        T val = 0;
        if(base == 2)
        {
            for(std::size_t k = 0; k < size; ++k)
            {
                val += static_cast<T>(get_element(vec, k)) * (T(1) << k);
            }
            return val;
        }
        T exp = 1;
        for(std::size_t k = 0; k < size; ++k)
        {
            val += static_cast<T>(get_element(vec, size - 1 - k)) * exp;
            exp *= base;
        }
        return val;
    }

    /**
    * @brief Build a word from a container in the spin convention (+spin is a set bit).
    */
    template<BitWord T, typename Container>
    [[nodiscard]] constexpr T baseToIntSpin(const Container& vec, double spin = 1.0)
    {
        const auto size = get_size(vec);
        T val = 0;
        for(std::size_t k = 0; k < size; ++k)
        {
            val += static_cast<T>((get_element(vec, k) / spin + 1.0) / 2.0) * (T(1) << k);
        }
        return val;
    }

    // #########################################################################
    // Bit extraction
    // #########################################################################

    /**
    * @brief Highest `count` bits of a size-bit word, as a number.
    */
    template<BitWord T>
    [[nodiscard]] constexpr T extractHigh(T n, std::size_t size, std::size_t count) noexcept
    {
        return static_cast<T>(static_cast<uint64_t>(n) >> (size - count));
    }

    /**
    * @brief Lowest `count` bits of a word, as a number.
    */
    template<BitWord T>
    [[nodiscard]] constexpr T extractLow(T n, std::size_t count) noexcept
    {
        return static_cast<T>(static_cast<uint64_t>(n) & BitOps::low_mask_64(count));
    }

    /**
    * @brief Gather the bits of n selected by a mask into a compact number.
    * The selected bits keep their order: the lowest selected bit becomes bit 0.
    * @param n word
    * @param mask positions of the bits to extract
    */
    template<BitWord T>
    [[nodiscard]] constexpr T extract(T n, uint64_t mask) noexcept
    {
        T res = 0;
        unsigned pos_mask = 0;
        unsigned pos_res = 0;
        while(mask)
        {
            if(mask & 1)
            {
                res |= static_cast<T>(((static_cast<uint64_t>(n) >> pos_mask) & 1u) << pos_res);
                ++pos_res;
            }
            mask >>= 1;
            ++pos_mask;
        }
        return res;
    }

    /**
    * @brief Mask for extract(): position p of the container sets bit (size - 1 - p).
    * @param positions container of site positions in [0, size)
    * @param size number of sites
    */
    template<BitWord T, typename Container>
    [[nodiscard]] constexpr T prepareMask(const Container& positions, std::size_t size) noexcept
    {
        T mask = 0;
        for(const auto& pos : positions)
        {
            mask |= static_cast<T>(T(1) << (size - 1 - pos));
        }
        return mask;
    }

    // #########################################################################
    // Products of site vectors
    // #########################################################################

    /**
    * @brief Conjugated dot product sum_i conj(l_i) r_i.
    */
    template<SiteContainer C1, SiteContainer C2>
    [[nodiscard]] constexpr auto cdotm(const C1& lv, const C2& rv)
    {
        using Result = std::decay_t<decltype(get_element(lv, 0) * get_element(rv, 0))>;
        Result acc = 0;
        const auto size = get_size(lv);
        for(std::size_t i = 0; i < size; ++i)
        {
            acc += std::conj(get_element(lv, i)) * get_element(rv, i);
        }
        return acc;
    }

    /**
    * @brief Dot product sum_i l_i r_i.
    */
    template<SiteContainer C1, SiteContainer C2>
    [[nodiscard]] constexpr auto dotm(const C1& lv, const C2& rv)
    {
        using Result = std::decay_t<decltype(get_element(lv, 0) * get_element(rv, 0))>;
        Result acc = 0;
        const auto size = get_size(lv);
        for(std::size_t i = 0; i < size; ++i)
        {
            acc += get_element(lv, i) * get_element(rv, i);
        }
        return acc;
    }
} // namespace Binary

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
