/******************************************************************************
 *
 *  @file src/common/flog.h
 *  @brief Logging utilities and level controls.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

#include <fstream>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

#include "directories.h"
#include "exceptions.h"
#include "files.h"
#include "signatures.h"
#include "str.h"
#include "time.h"

extern std::recursive_mutex logMutex;

// ######################################################## L O G   L E V E L S ########################################################

extern int LASTLVL;

/**
 * @brief Prints the log level based on a given input.
 * @param _lvl Tabulation level.
 */
inline void logLvl(unsigned int _lvl) {
    while (_lvl--)
        std::cout << "\t";
    std::cout << "->";
}

/**
 * @brief Stores the types of the logger for the program.
 */
enum LOG_TYPES
{
    INFO,
    TIME,
    ERROR,
    TRACE,
    CHOICE,
    DEBUG,
    FINISH,
    WARNING
};

BEGIN_ENUM(LOG_TYPES)
{
    DECL_ENUM_ELEMENT(INFO),
    DECL_ENUM_ELEMENT(TIME),
    DECL_ENUM_ELEMENT(ERROR),
    DECL_ENUM_ELEMENT(TRACE),
    DECL_ENUM_ELEMENT(CHOICE),
    DECL_ENUM_ELEMENT(DEBUG),
    DECL_ENUM_ELEMENT(FINISH),
    DECL_ENUM_ELEMENT(WARNING)
}
END_ENUM(LOG_TYPES);

// ##########################################################################################################################################

#ifdef _DEBUG
    // Debug log macro: logs additional debug information
    #define LOG_DEBUG(MSG, INFORMATION)                                                 \
        do {                                                                            \
            LOGINFO(INFORMATION, LOG_TYPES::DEBUG, 0);                                  \
            LOGINFO(MSG, LOG_TYPES::DEBUG, 1);                                          \
        } while (0)
#else
    // Debug macro is disabled in release mode
    #define LOG_DEBUG(MSG, INFORMATION)
#endif

// Error log macro: logs an error message and throws an exception
#define LOG_ERROR(MSG)                                                                  \
    do {                                                                                \
        ::std::string errMsg = ::std::string(MSG) + " -- " + ::std::string(__func__);   \
        LOGINFO(errMsg, LOG_TYPES::ERROR, 0);                                           \
        throw ::std::runtime_error(errMsg);                                             \
    } while (0)
// ##########################################################################################################################################

// --- create log file if necessary ---
#ifdef LOG_FILE
    inline const std::string LOG_DIR                = "LOG" + kPS;
    static inline std::string LOG_FILENAME          = "log";
    static clk::time_point LOG_TIME;
#endif

inline void SET_LOG_TIME() {
#ifdef LOG_FILE
    createDir(LOG_DIR);
    LOG_TIME            =       clk::now();
    LOG_FILENAME        =       "." + kPS + "LOG" + kPS + "log_" + prettyTime(LOG_TIME) + ".txt";
    std::ofstream file(LOG_FILENAME);
#endif
};

#ifdef LOG_FILE
/**
 * @brief Appends a message to the log file.
 * @param _msg Message to be written.
 * @param _typ Type of the message.
 * @param _lvl Tabulation level.
 */
template <typename _T>
inline void logToFile(const _T& _msg, LOG_TYPES _typ, unsigned int _lvl)
{
    std::ofstream _file;
    openFile(_file, LOG_FILENAME, std::ios::app);
    // check level of log
    if (_lvl > 0)
        _file << "->";
    while (_lvl--)
        _file << "\t";
    // write to the file
    _file << "[" << getSTR_LOG_TYPES(_typ) << "]" << _msg << std::endl;
    _file.close();
}
#endif

// ##########################################################################################################################################

/**
 * @brief Prints the log for the message using a specific log type.
 * @param _msg Message to be printed.
 * @param _typ Type of the message (one of INFO, TIME, ERROR, TRACE, CHOICE, FINISH, WARNING).
 * @param _lvl Tabulation level.
 */
template <typename _T>
inline void LOGINFO(const _T& _msg, LOG_TYPES _typ, unsigned int _lvl)
{
    std::lock_guard<std::recursive_mutex> lock(logMutex);
#ifndef _DEBUG
    if(_typ == LOG_TYPES::DEBUG)
        return;
#endif // _DEBUG

    std::cout << "[" << prettyTime() << "]";
    std::cout << "[" << getSTR_LOG_TYPES(_typ) << "]";
    logLvl(_lvl);
    std::cout << _msg << std::endl;
#ifdef LOG_FILE
    logToFile(_msg, _typ, _lvl);
#endif
}

/**
 * @brief Prints the log for the message, with or without the timestamp.
 * @param _msg Message to be printed.
 * @param _typ Type of the message.
 * @param _lvl Tabulation level.
 * @param _time Print the timestamp and the type?
 */
template<typename _T>
inline void LOGINFOT(const _T& _msg, LOG_TYPES _typ, unsigned int _lvl, bool _time)
{
    std::lock_guard<std::recursive_mutex> lock(logMutex);
#ifndef _DEBUG
    if(_typ == LOG_TYPES::DEBUG)
        return;
#endif // _DEBUG
    if (_time)
        return LOGINFO(_msg, _typ, _lvl);
    else
    {
        logLvl(_lvl);
        std::cout << _msg << std::endl;
#ifdef LOG_FILE
        logToFile(_msg, _typ, _lvl);
#endif
    };
};

// ##########################################################################################################################################

/**
 * @brief Prints the log info for a string message. Splits a multi-line message into lines.
 * @param _msg Message to be printed.
 * @param _typ Type of the message (one of INFO, TIME, ERROR, TRACE, CHOICE, FINISH, WARNING).
 * @param _lvl Tabulation level.
 */
template<>
inline void LOGINFO(const std::string& _msg, LOG_TYPES _typ, unsigned int _lvl)
{
    std::lock_guard<std::recursive_mutex> lock(logMutex);
#ifndef _DEBUG
    if(_typ == LOG_TYPES::DEBUG)
        return;
#endif // _DEBUG

    // check if the message contains the new line characters
    if (_msg.find("\n") != std::string::npos)
    {
        auto _msgs = splitStr(_msg, "\n");
        for (auto& i : _msgs)
            LOGINFO(i, _typ, _lvl);
        return;
    }

    std::cout << "[" << prettyTime() << "]";
    std::cout << "[" << getSTR_LOG_TYPES(_typ) << "]";
    logLvl(_lvl);
    std::cout << _msg << std::endl;

#ifdef LOG_FILE
    logToFile(_msg, _typ, _lvl);
#endif
}

// ##########################################################################################################################################

/**
 * @brief Prints the log info with the global level added to the given one.
 * @param _msg Message to be printed.
 * @param _typ Type of the message (one of INFO, TIME, ERROR, TRACE, CHOICE, FINISH, WARNING).
 * @param _lvl Tabulation level.
 */
template <typename _T>
inline void LOGINFOG(const _T& _msg, LOG_TYPES _typ, unsigned int _lvl)
{
    LOGINFO(_msg, _typ, _lvl + LASTLVL);
}

// ##########################################################################################################################################

/**
 * @brief Logs the global title at a specific level.
 * @param _msg Message to be printed.
 * @param _typ Type of the message (one of INFO, TIME, ERROR, TRACE, CHOICE, FINISH, WARNING).
 * @param _desired_size Width of the log columns.
 * @param fill Filling the empty space with that character.
 * @param _lvl Tabulation level.
 */
inline void LOGINFO(const std::string& _msg,
                    LOG_TYPES _typ,
                    unsigned int _desired_size,
                    char fill,
                    unsigned int _lvl   = 0)
{
    auto _tailLen   = _msg.size();
    auto _lvlLen    = 2 + _lvl * 3 * 2;

    // check the length
    if (_tailLen + _lvlLen >= _desired_size)
    {
        LOGINFO(_msg, _typ, _lvl);
        return;
    }

    // check the size of the fill
    auto fillSize   = _desired_size - _tailLen;
    fillSize        = fillSize + (!(_tailLen == 0) ? 0 : 2);
    fillSize        = fillSize - (!(_tailLen % 2 == 0) ? 1 : 0);

    std::string out = "";

    // append first
    for (auto i = 0ull; i < fillSize; ++i)
        out         = out + fill;

    // append text
    if(!(_tailLen == 0))
        out         = out + " " + _msg + " ";

    // append last
    for (auto i = 0ull; i < fillSize; ++i)
        out         = out + fill;

    LOGINFO(out, _typ, _lvl);
}

// ##########################################################################################################################################

/**
 * @brief Logs the information stored in the vector.
 * @param _msg Vector with elements to be printed.
 * @param _typ Type of the message (one of INFO, TIME, ERROR, TRACE, CHOICE, FINISH, WARNING).
 * @param _lvl Tabulation level.
 */
template<typename _T>
inline void LOGINFO(const std::vector<_T>& _msg, LOG_TYPES _typ, unsigned int _lvl = 0)
{
    for (auto& i : _msg)
    {
        LOGINFOT(STR(i), _typ, _lvl, false);
    }
}

template <>
inline void LOGINFO(const std::vector<std::string>& _msg, LOG_TYPES _typ, unsigned int _lvl)
{
    for (auto& i : _msg)
    {
        LOGINFOT(i, _typ, _lvl, false);
    }
}

// ##########################################################################################################################################

/**
 * @brief Breakline loginfo.
 * @param _n Number of lines to break.
 */
inline void LOGINFO(unsigned int _n)
{
    std::string _out    =   "";
    for (unsigned int i = 0; i < _n; ++i)
        _out            +=  "\n";
    LOGINFO(_out, LOG_TYPES::TRACE, 0, '#');
}

// ##########################################################################################################################################

/**
 * @brief Logs the timestamp difference from now (in milliseconds) - for timestamping.
 * @param _t Timestamp to be used for the time difference.
 * @param funName Name of the function or method to be timestamped.
 * @param _lvl Log level.
 */
inline void LOGINFO(const clk::time_point& _t, const std::string& funName, unsigned int _lvl = 0)
{
    LOGINFO("Function: " + funName + " took:",  LOG_TYPES::TIME, _lvl);
    LOGINFO(STR(t_ms(_t)) + " ms",              LOG_TYPES::TIME, _lvl + 1);
}

// ##########################################################################################################################################

/**
 * @brief Changes the external level.
 * @param _lvl New external level.
 */
inline void LOGINFO_CH_LVL(unsigned int _lvl)
{
    LASTLVL = _lvl;
}

// -----------------------------------------------------------------------------
//! EOF
// -----------------------------------------------------------------------------
