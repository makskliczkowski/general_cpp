/******************************************************************************
 *
 *  @file src/common/exceptions.h
 *  @brief Custom exception handling classes and catch handlers.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

#include <exception>
#include <stdexcept>
#include <string>

#include "signatures.h"
#include "str.h"

inline constexpr auto LOG_LVL0 = "";
inline constexpr auto LOG_LVL1 = "\t->";
inline constexpr auto LOG_LVL2 = "\t\t->";
inline constexpr auto LOG_LVL3 = "\t\t\t->";
inline constexpr auto LOG_LVL4 = "\t\t\t\t->";

// ######################################################## E X C E P T I O N S ########################################################
namespace EXCEPTIONENUM
{
    enum EXCEPTIONS
    {
        UNDEFINED   = 0,
        RUNTIME     = 1,
        BAD_ALOC    = 2,
        EXCEPTION   = 3,
        FILEE       = 4
    };

    BEGIN_ENUM(EXCEPTIONS)
    {
        DECL_ENUM_ELEMENT(UNDEFINED),
        DECL_ENUM_ELEMENT(RUNTIME),
        DECL_ENUM_ELEMENT(BAD_ALOC),
        DECL_ENUM_ELEMENT(EXCEPTION),
        DECL_ENUM_ELEMENT(FILEE)
    }
    END_ENUM(EXCEPTIONS);
};

class ExceptionHandler
{
public:
    /**
     * @brief Prints the exception and terminates the program with the exception code.
     * @param _what Text of the exception.
     * @param _msg Message of the caller.
     * @param _ex Kind of the exception, also the exit code.
     */
    [[noreturn]] static void printException(const std::string& _what, const std::string& _msg, EXCEPTIONENUM::EXCEPTIONS _ex = EXCEPTIONENUM::EXCEPTIONS::UNDEFINED);

    /**
     * @brief Rethrows the stored exception and reports it through printException.
     * @param _ePtr Stored exception.
     * @param _msg Message of the caller.
     */
    static void handleExceptions(std::exception_ptr _ePtr, const std::string& _msg);
};

#define BEGIN_CATCH_HANDLER             try
#define END_CATCH_HANDLER(message, DO)  catch(...){ ExceptionHandler::handleExceptions(std::current_exception(), message); DO;}

// -----------------------------------------------------------------------------
//! EOF
// -----------------------------------------------------------------------------
