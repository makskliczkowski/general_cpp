/******************************************************************************
 *
 *  @file src/common/str.h
 *  @brief String utilities, formatting, precise conversion, and colorizer.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once
#include <string>
#include <string_view>
#include <vector>
#include <iostream>
#include <sstream>
#include <charconv>
#include <concepts>
#include <type_traits>
#include <complex>
#include <tuple>
#include <utility>
#include <cstdint>

template<class T>
using v_3d = std::vector<std::vector<std::vector<T>>>;              // 3d vector
template<class T>
using v_2d = std::vector<std::vector<T>>;                           // 2d vector
template<class T>
using v_1d = std::vector<T>;                                        // 1d vector
template<class T>
using t_3d = std::tuple<T, T, T>;                                   // 3d tuple
template<class T>
using t_2d = std::pair<T, T>;                                       // 2d tuple - pair

using SSTR      = ::std::string;
using strVec    = v_1d<::std::string>;


// ############################################################### P R E C I S E   S T R I N G ###############################################################

/**
* @brief Changes a value to a string with a given precision
* @param v Value to be transformed
* @param n Precision default 2
* @param scientific Use the scientific format instead of the fixed one
* @return String of a value
*/
template <typename _T>
inline std::string str_p(const _T v, const int n = 2, bool scientific = false) {
    // Fast path for the common float/double case: std::to_chars writes into a
    // stack buffer with no stream construction, allocation or locale lookup,
    // matching the old std::fixed / std::scientific formatting byte-for-byte.
    if constexpr (std::is_same_v<_T, float> || std::is_same_v<_T, double>) {
        char _buf[64];
        const auto _fmt = scientific ? std::chars_format::scientific
                                     : std::chars_format::fixed;
        const auto _res = std::to_chars(_buf, _buf + sizeof(_buf), v, _fmt, n);
        return std::string(_buf, _res.ptr);
    } else {
        std::ostringstream out;
        out.precision(n);
        if (scientific)
            out << std::scientific;
        else
            out << std::fixed;
        out << v;
        return out.str();
    }
}

template <>
inline std::string str_p(const int v, const int n, bool scientific) {
    (void)n; (void)scientific;  // integers ignore precision / scientific
    char _buf[32];
    const auto _res = std::to_chars(_buf, _buf + sizeof(_buf), v);
    return std::string(_buf, _res.ptr);
}

template <>
inline std::string str_p(const std::complex<double> v, const int n, bool scientific) {
    char buf[128];
    const auto fmt = scientific ? std::chars_format::scientific : std::chars_format::fixed;
    char* p = buf;
    *p++ = '[';
    auto r = std::to_chars(p, buf + sizeof(buf) - 4, v.real(), fmt, n);
    p = r.ptr; *p++ = ','; *p++ = ' ';
    r = std::to_chars(p, buf + sizeof(buf) - 1, v.imag(), fmt, n);
    p = r.ptr; *p++ = ']';
    return std::string(buf, p);
}
template <>
inline std::string str_p(std::string_view v, [[maybe_unused]] const int n, [[maybe_unused]] bool scientific) {
    return std::string(v);
}
template <>
inline std::string str_p(const char* v, [[maybe_unused]] const int n, [[maybe_unused]] bool scientific) {
    return SSTR(v);
}
template <>
inline std::string str_p(strVec v, [[maybe_unused]] const int n, [[maybe_unused]] bool scientific) {
    if (v.empty()) return {};
    std::size_t total = v.size() - 1;
    for (const auto& s : v) total += s.size();
    std::string out; out.reserve(total);
    for (std::size_t i = 0; i < v.size(); ++i) {
        if (i) out += ' ';
        out += v[i];
    }
    return out;
}

/**
* @brief Converts a number to a string with std::to_string.
*/
template <typename _T>
[[nodiscard]] inline std::string STR(const _T& v)
{
    return std::to_string(v);
}

/**
* @brief Converts a value to a string in the scientific format, precision 2.
*/
template <typename _T>
[[nodiscard]] inline std::string STRS(const _T& v)
{
    return str_p(v, 2, true);
}

/**
* @brief Converts a value to a string in the fixed format with the given precision.
*/
template <typename _T>
[[nodiscard]] inline std::string STRP(const _T& v, int prec)
{
    return str_p(v, prec);
}

/**
* @brief Converts a value to a string in the scientific format with the given precision.
*/
template <typename _T>
[[nodiscard]] inline std::string STRPS(const _T& v, int prec)
{
    return str_p(v, prec, true);
}

namespace StrParser
{
    // ############################################################### C O L O R I Z E ###############################################################

    struct StrColors
    {
        static inline std::string black     = "\033[30m";
        static inline std::string red       = "\033[31m";
        static inline std::string green     = "\033[32m";
        static inline std::string yellow    = "\033[33m";
        static inline std::string blue      = "\033[34m";
        static inline std::string magenta   = "\033[35m";
        static inline std::string cyan      = "\033[36m";
        static inline std::string white     = "\033[37m";
    };

    template <typename _T = std::string>
    inline std::string colorize(const _T& v, std::string_view color = StrColors::white) 
    {
        return std::string(color) + str_p(v) + "\033[0m";
    }

    // ###################################################################################################################################

    [[nodiscard]] bool isNumber(std::string_view s);
    [[nodiscard]] bool isAlphanum(std::string_view s);
    [[nodiscard]] bool contanins(std::string_view s, std::string_view sub);

    // ###################################################################################################################################

    [[nodiscard]] strVec split(std::string_view s, char delimiter = '\t');
    [[nodiscard]] strVec split(std::string_view s, std::string_view delimiter = "\t");
};


// ############################################################### V E C T O R I Z E ###############################################################

[[nodiscard]] strVec splitStr(std::string_view s, std::string_view delimiter = "\t");

// ############################################################### S E P A R A T E D   S T R I N G ###############################################################

/**
* @brief Writes the elements separated by a character into a string or a stream.
* @details A string sink receives the elements joined by the separator. A stream sink
*          receives every element padded to the given width.
* @tparam Sink std::string or a type derived from std::ostream.
* @param out Sink to be written to.
* @param sep Separator character.
* @param width Column width of one element (stream sink only).
* @param prec Precision of the numbers.
* @param scien Use the scientific format.
* @param trailing Put the separator after the last element too.
* @param elements Values to be written.
*/
template <typename Sink, typename... Types>
    requires (std::same_as<Sink, std::string> || std::derived_from<Sink, std::ostream>)
inline void sepP(Sink& out, char sep, uint16_t width, uint16_t prec, bool scien, bool trailing, Types... elements)
{
    bool first = true;
    auto put = [&](const auto& arg)
    {
        const std::string text = str_p(arg, prec, scien);
        if constexpr(std::is_same_v<Sink, std::string>)
        {
            if(!first && !trailing)
                out += sep;
            out += text;
            if(trailing)
                out += sep;
        }
        else
        {
            if(!first && !trailing)
                out << sep;
            out.width(width);
            out << text;
            if(trailing)
                out << sep;
        }
        first = false;
    };
    (put(elements), ...);
}

template <typename... Types>
inline void strSeparatedP(std::string& out, char sep, uint16_t prec, Types... elements) {
    sepP(out, sep, 0, prec, false, false, elements...);
}

template <typename... Types>
inline void strSeparatedS(std::string& out, char sep, Types... elements) {
    sepP(out, sep, 0, 2, true, false, elements...);
}

template <typename... Types>
inline void strSeparated(std::string& out, char sep, Types... elements) {
    sepP(out, sep, 0, 2, false, false, elements...);
}

/**
* @brief Checks if a given string ends with a specified suffix.
* @param _str The string to be checked.
* @param _suf The suffix to be checked for.
* @return true if `_str` ends with `_suf`, false otherwise.
*/
[[nodiscard]] inline bool endsWith(std::string_view _str, std::string_view _suf)
{
    return _str.size() >= _suf.size() && 0 == _str.compare(_str.size() - _suf.size(), _suf.size(), _suf);
}

// -----------------------------------------------------------------------------
//! EOF
// -----------------------------------------------------------------------------