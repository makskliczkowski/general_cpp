/******************************************************************************
 *
 *  @file src/common/containers/vector_init.h
 *  @brief Initialization of std::vector with simple sequences.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *
 *  @copyright (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

#include <numeric>
#include <type_traits>
#include <vector>

// -----------------------------------------------------------------------------

namespace Vectors
{
    // ###################### I N I T I A L I Z A T I O N ######################

    /*
    * @brief Creates a vector from a to (a + N - 1)
    * @param N size of the vector
    * @param a starting point
    */
    template<typename _T1, typename = typename std::enable_if<std::is_arithmetic<_T1>::value, _T1>::type>
    inline std::vector<_T1> vecAtoB(_T1 N, _T1 a = 0)
    {
        std::vector<_T1> idxs(N);
        std::iota(idxs.begin(), idxs.end(), a);
        return idxs;
    }
};

// -----------------------------------------------------------------------------
//! EOF
// -----------------------------------------------------------------------------
