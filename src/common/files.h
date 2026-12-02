/******************************************************************************
 *
 *  @file src/common/files.h
 *  @brief Safe file opening and formatting utilities.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

#include <cstdint>
#include <fstream>
#include <ios>
#include <iostream>
#include <stdexcept>
#include <string>

#include "exceptions.h"
#include "str.h"
#include "time.h"

// ################################################## FILE AND STREAMS ##################################################

/**
 * @brief Opens a file that is specified previously.
 * @param file Stream to be opened.
 * @param fileName Name of the file to be opened.
 * @param mode Open mode of the file.
 * @return 1 if the file was opened. A failure is reported through the exception handler.
 */
template <typename T>
inline int openFile(T& file, const std::string& fileName, std::ios_base::openmode mode = std::ios::out) {
    BEGIN_CATCH_HANDLER
    {
        file.open(fileName, mode);
        if (!file.is_open())
        {
            throw std::runtime_error("Couldn't open a file: " + fileName + "\n");
        }
    }
    END_CATCH_HANDLER("Exception opening/reading/closing file", ;)
    return 1;
}

// ######################################################## PRINT SEPARATED

/**
 * @brief Prints the elements separated by a character, each in a column of a given width. Includes the precision.
 * @param output Output stream.
 * @param sep Separator to be used.
 * @param width Width of one element column for printing.
 * @param endline Add an end of line at the end?
 * @param prec Precision of the numbers.
 * @param elements Values to be printed.
 */
template <typename... Types>
inline void printSeparatedP(std::ostream& output, char sep, uint16_t width, bool endline, uint16_t prec, Types... elements) {
    sepP(output, sep, width, prec, false, true, elements...);
    if (endline)
    {
        output << std::endl;
    }
}

/**
 * @brief Prints the elements separated by a character, each in a column of a given width. Precision 8.
 * @param output Output stream.
 * @param sep Separator to be used.
 * @param width Width of one element column for printing.
 * @param endline Add an end of line at the end?
 * @param elements Values to be printed.
 */
template <typename... Types>
inline void printSeparated(std::ostream& output, char sep, uint16_t width, bool endline, Types... elements) {
    printSeparatedP(output, sep, width, endline, 8, elements...);
}

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
