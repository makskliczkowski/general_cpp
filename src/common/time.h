/******************************************************************************
 *
 *  @file src/common/time.h
 *  @brief High-resolution timer, scoped timing, and time formatting.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

#include <chrono>
#include <cstddef>
#include <ctime>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "exceptions.h"
#include "str.h"

// ######################################################## T I M E   F U N C T I O N S ########################################################
#if defined (_MSC_VER)
    using clk                   =               std::chrono::steady_clock;
#elif defined (__linux__)
    using clk                   =               std::chrono::system_clock;
#else
    using clk                   =               std::chrono::steady_clock;
#endif

using clkS                      =               std::chrono::system_clock;
#define NOW                                     std::chrono::high_resolution_clock::now()

/**
 * @brief The time between two time points, counted in the given duration unit.
 * @tparam Unit A std::chrono duration type, e.g. std::chrono::seconds.
 * @param end Later time point.
 * @param start Earlier time point.
 * @return The whole number of units in end - start.
 */
template <typename Unit>
[[nodiscard]] inline long double durationCount(clk::time_point end, clk::time_point start)
{
    return static_cast<long double>(std::chrono::duration_cast<Unit>(end - start).count());
}

/**
 * @brief The duration in seconds from a given time point.
 * @param start Point in time from which the interval is calculated.
 * @param end Optional end of the interval. The current time is used if it is missing.
 */
[[nodiscard]] inline long double t_s(clk::time_point start)                             { return durationCount<std::chrono::seconds>(NOW, start);               }
[[nodiscard]] inline long double t_s(clk::time_point start, clk::time_point end)        { return durationCount<std::chrono::seconds>(end, start);               }
[[nodiscard]] inline std::string TS(clk::time_point start)                              { return STRP(t_s(start), 3) + " s";                                    }
[[nodiscard]] inline std::string TS(clk::time_point start, clk::time_point end)         { return STRP(t_s(start, end), 3) + " s";                               }

/**
 * @brief The duration in milliseconds from a given time point.
 * @param start Point in time from which the interval is calculated.
 * @param end Optional end of the interval. The current time is used if it is missing.
 */
[[nodiscard]] inline long double t_ms(clk::time_point start)                            { return durationCount<std::chrono::milliseconds>(NOW, start);          }
[[nodiscard]] inline long double t_ms(clk::time_point start, clk::time_point end)       { return durationCount<std::chrono::milliseconds>(end, start);          }
[[nodiscard]] inline std::string TMS(clk::time_point start)                             { return STRP(t_ms(start), 3) + " ms";                                  }
[[nodiscard]] inline std::string TMS(clk::time_point start, clk::time_point end)        { return STRP(t_ms(start, end), 3) + " ms";                             }

/**
 * @brief The duration in microseconds from a given time point.
 * @param start Point in time from which the interval is calculated.
 * @param end Optional end of the interval. The current time is used if it is missing.
 */
[[nodiscard]] inline long double t_mus(clk::time_point start)                           { return durationCount<std::chrono::microseconds>(NOW, start);          }
[[nodiscard]] inline long double t_mus(clk::time_point start, clk::time_point end)      { return durationCount<std::chrono::microseconds>(end, start);          }
[[nodiscard]] inline std::string TMUS(clk::time_point start)                            { return STRP(t_mus(start), 3) + " mus";                                }
[[nodiscard]] inline std::string TMUS(clk::time_point start, clk::time_point end)       { return STRP(t_mus(start, end), 3) + " mus";                           }

inline constexpr auto PRETTY_TIME_FORMAT        = "%Y-%m-%d_%H:%M:%S";  // strftime format
inline constexpr auto PRETTY_TIME_FORMAT_MS     = ".%03Id";             // printf format

// ##################################################################################################################################

// ######################################################## T I M E R ###############################################################

// ##################################################################################################################################

/**
 * @brief Named time points and the time elapsed between them.
 */
class Timer
{
public:
    enum class TimePrecision { MICROSECONDS = 0, MILLISECONDS = 1, SECONDS = 2 };
protected:
    const static inline std::string _startName  = "start";
    std::string _last                           = "start";
    size_t _iter                                = 0;
    clk::time_point _start;
    std::vector<clk::time_point> _timestamps;
    std::map<std::string, size_t> _timestampNames;

public:

    // ########### C O N S T R C T ###########

    Timer()                                     { this->reset(); };
    void reset(clk::time_point _t = NOW);

    // ############# S E T T E R S #############

    void checkpoint(const std::string& _name);

    // ############# G E T T E R S #############

    template <typename _T1>
        requires std::is_arithmetic_v<_T1>
    clk::time_point point(_T1 _idx);

    clk::time_point point(const std::string& _name);
    std::vector<clk::time_point> point() const;
    clk::time_point start() const;
    clk::time_point end() const;

    // ############# E L A P S E D #############

    template <typename _T1, typename _R = std::string>
        requires std::is_arithmetic_v<_T1>
    _R elapsed(_T1 _point, _T1 _start = 0, TimePrecision _prec = TimePrecision::MICROSECONDS);
    template <typename _T1, typename _R = std::string>
        requires std::is_arithmetic_v<_T1>
    _R elapsed(_T1 _point, TimePrecision _prec = TimePrecision::MICROSECONDS);

    template <typename _R = std::string>
    _R elapsed(const std::string& _point, const std::string& _since, TimePrecision _prec = TimePrecision::MICROSECONDS);
    template <typename _R = std::string>
    _R elapsed(const std::string& _point, TimePrecision _prec = TimePrecision::MICROSECONDS);
};

// ##################################################################################################################################

/**
 * @brief Formats a time as a local date and time string.
 * @param now Time to be formatted. The current time is the default.
 * @return The formatted time.
 */
std::string prettyTime(std::time_t now = std::time(0));

// ##################################################################################################################################

// ######################################################## S C O P E D   T I M E R #################################################

// ##################################################################################################################################

/**
 * @brief RAII scope timer.
 * @details Times the lifetime of the object and, on destruction, either reports the
 *          elapsed time to stdout (with a label) or writes it into a caller-owned sink.
 */
class ScopedTimer
{
public:
    // report to stdout on destruction
    explicit ScopedTimer(std::string _label)
        : _label(std::move(_label)), _start(NOW) {}
    // write the elapsed seconds into _sink on destruction (no printing)
    explicit ScopedTimer(long double* _sink)
        : _sink(_sink), _start(NOW) {}

    ScopedTimer(const ScopedTimer&)             = delete;
    ScopedTimer& operator=(const ScopedTimer&)  = delete;

    // elapsed seconds so far, without ending the scope
    [[nodiscard]] long double seconds() const   { return t_s(this->_start); }

    ~ScopedTimer()
    {
        const long double _elapsed = t_s(this->_start);
        if (this->_sink)
            *this->_sink = _elapsed;
        else
            std::cout << this->_label << " -> time : " << _elapsed << " s" << std::endl;
    }

private:
    std::string         _label;
    long double*        _sink   = nullptr;
    clk::time_point     _start;
};

/**
 * @brief Times the execution of a callable object.
 * @param func Callable object (lambda, function pointer, functor).
 * @param args Arguments to pass to the callable.
 * @return If the callable returns void, returns elapsed time in seconds as double.
 *         Otherwise, returns std::pair of the result and elapsed time in seconds.
 */
template <typename Func, typename... Args>
inline auto timeCall(Func&& func, Args&&... args) {
    auto start = clk::now();
    if constexpr (std::is_void_v<std::invoke_result_t<Func, Args...>>) {
        std::invoke(std::forward<Func>(func), std::forward<Args>(args)...);
        auto end = clk::now();
        return std::chrono::duration<double>(end - start).count();
    } else {
        auto result = std::invoke(std::forward<Func>(func), std::forward<Args>(args)...);
        auto end = clk::now();
        return std::make_pair(result, std::chrono::duration<double>(end - start).count());
    }
}

// -----------------------------------------------------------------------------
//! EOF
// -----------------------------------------------------------------------------
