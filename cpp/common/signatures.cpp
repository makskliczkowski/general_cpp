/******************************************************************************
 *
 *  @file cpp/common/signatures.cpp
 *  @brief Compile-time check of the language standard.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#include "../../src/common/signatures.h"

#if defined(_MSVC_LANG)
    static_assert(_MSVC_LANG >= 202002L, "general_cpp requires a C++20 compiler");
#else
    static_assert(__cplusplus >= 202002L, "general_cpp requires a C++20 compiler");
#endif

// -----------------------------------------------------------------------------
//! EOF
// -----------------------------------------------------------------------------
