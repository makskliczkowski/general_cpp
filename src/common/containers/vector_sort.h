/******************************************************************************
 *
 *  @file src/common/containers/vector_sort.h
 *  @brief Sorting helpers for iterator ranges.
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
#include <iterator>
#include <utility>

// -----------------------------------------------------------------------------

namespace Vectors
{
    // ############################# S O R T I N G #############################

    template <class VectorIterator, typename Compare>
    inline void bubbleSort(VectorIterator _b, VectorIterator _e, Compare compare, std::size_t* _comparisons = nullptr)
    {
        auto _distance  = std::distance(_b, _e);
        // return already
        if (_distance <= 0)
        {
            return;
        }

        // access each element
        for (auto i = 0; i < _distance; i++)
        {
            // compare elements
            for (auto j = 0; j < _distance - i; j++)
            {
                if (compare(*(_b + i), (*(_b + j))))
                {
                    if(_comparisons)
                    {
                        *_comparisons += 1;
                    }
                    // swap 'em
                    std::swap(*(_b + i), (*(_b + j)));
                }
            }
        }
    };
};

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
