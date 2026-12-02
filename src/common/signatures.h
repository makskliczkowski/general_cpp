/******************************************************************************
 *
 *  @file src/common/signatures.h
 *  @brief Enum-to-string helpers and constructor / destructor call tracing.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

#include <filesystem>
#include <string>
#include <utility>

// ################################################################################################################

#define DECL_ENUM_ELEMENT( element )        #element
#define BEGIN_ENUM( ENUM_NAME )             static const char* eSTR##ENUM_NAME []               =
#define END_ENUM( ENUM_NAME )                   ; inline const char* getSTR_##ENUM_NAME(enum        \
                                                                        ENUM_NAME index)                            \
                                                        { return eSTR##ENUM_NAME [index]; };

// ################################################################################################################

#ifdef _MSC_VER
    #include <intrin.h>
    #include <nmmintrin.h>
    #define __builtin_popcount __popcnt
    #define __builtin_popcountll _mm_popcnt_u64
#endif

// ################################################################################################################

/**
 * @brief Returns the canonical form of a given file path.
 * @details Converts the path to an absolute path with symbolic links and relative
 *          components resolved. If the conversion fails, the original path is returned.
 * @param file The file path to be converted.
 * @return The canonical path, or the original path if the conversion fails.
 */
[[nodiscard]] inline std::string canonical_file(const char* file)
{
    try {
        return std::filesystem::canonical(file).string();
    }
    catch (...) {
        return file;
    }
}
#define FILE_LINE "[" << canonical_file(__FILE__) << ":" << __LINE__ << "]"

#if defined(_DEBUG)
    #include <iostream>

    #define CLASS_NAME(type) typeid(type).name()
    #define FUN_SIGNATURE __func__

    #define DESTRUCTOR_CALL         \
        ::std::cout << FILE_LINE << " " << FUN_SIGNATURE << " ->\t destructor called" << ::std::endl;
    #define DESTRUCTOR_CALL_T(type) \
        ::std::cout << FILE_LINE << " " << CLASS_NAME(type) << "::" << FUN_SIGNATURE << " ->\t destructor called" << ::std::endl;
    #define CONSTRUCTOR_CALL        \
        ::std::cout << FILE_LINE << " " << FUN_SIGNATURE << " ->\t constructor called" << ::std::endl;
    #define CONSTRUCTOR_CALL_T(type)\
        ::std::cout << FILE_LINE << " " << CLASS_NAME(type) << "::" << FUN_SIGNATURE << " ->\t constructor called" << ::std::endl;
#else
    #define DESTRUCTOR_CALL
    #define DESTRUCTOR_CALL_T(type)
    #define CONSTRUCTOR_CALL
    #define CONSTRUCTOR_CALL_T(type)
#endif

// -----------------------------------------------------------------------------
//! EOF
// -----------------------------------------------------------------------------
