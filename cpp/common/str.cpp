/******************************************************************************
 *
 *  @file cpp/common/str.cpp
 *  @brief Implementations for string parsing, splitting, and checking.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#include "../../src/common/str.h"

#include <cctype>

// ######################################################## STRING RELATED FUNCTIONS ########################################################

/**
* @brief Splits string according to the delimiter
* @param s a string to be split
* @param delimiter a delimiter. Default = '\\t'
* @return Split string
*/
strVec splitStr(std::string_view s, std::string_view delimiter)
{
    return StrParser::split(s, delimiter);
}

// ###################################################################################################################################

/**
* @brief Checks if the string is a alphanumeric
* @param s a string to check
* @returns true if the string is a alphanumeric
*/
bool StrParser::isAlphanum(std::string_view s)
{
    if (s.empty())
        return false;
    for (auto c : s)
        if (!std::isalnum(static_cast<unsigned char>(c)))
            return false;
    return true;
}

// ###################################################################################################################################

/**
* @brief Checks if the string is a number
* @param s a string to check
* @returns true if the string is a number
*/
bool StrParser::isNumber(std::string_view s)
{
    if (s.empty())
        return false;
    for (auto c : s)
        if (!std::isdigit(static_cast<unsigned char>(c)))
            return false;
    return true;
}

// ###################################################################################################################################

/**
* @brief Checks if the string contains a substring
* @param s a string to check
* @param sub a substring to check
* @returns true if the string contains a substring
*/
bool StrParser::contanins(std::string_view s, std::string_view sub)
{
    return s.find(sub) != std::string::npos;
}

// ###################################################################################################################################

/**
* @brief Splits string according to the delimiter
* @param s a string to be split
* @param delimiter a delimiter. Default = '\\t'
* @returns split string
*/
strVec StrParser::split(std::string_view s, char delimiter)
{
    return split(s, std::string_view(&delimiter, 1));
}

/**
* @brief Splits string according to the delimiter
* @param s a string to be split
* @param delimiter a delimiter. Default = '\\t'
* @returns split string
*/
strVec StrParser::split(std::string_view s, std::string_view delimiter)
{
    std::size_t pos_start   = 0;
    std::size_t pos_end     = 0;
    strVec res              = {};

    while ((pos_end = s.find(delimiter, pos_start)) != std::string_view::npos) {
        res.emplace_back(s.substr(pos_start, pos_end - pos_start));
        pos_start = pos_end + delimiter.size();
    }
    res.emplace_back(s.substr(pos_start));
    return res;
}

// -----------------------------------------------------------------------------
//! EOF
// -----------------------------------------------------------------------------
