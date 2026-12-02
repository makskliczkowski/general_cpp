/******************************************************************************
 *
 *  @file src/common/directories.h
 *  @brief Directory creation and separator utilities.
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

#include "str.h"

namespace fs = std::filesystem;

// --- K PATH SEPARATOR : DIRECTORY SEPARATOR ---
inline const std::string kPS(1, static_cast<char>(fs::path::preferred_separator));

// ############################################################# DIRECTORIES #############################################################

/**
 * @brief Appends the OS separator to the folder.
 * @param folder Folder to be appended.
 * @return The folder followed by the OS separator.
 */
template <typename _T>
[[nodiscard]] std::string makeDir(const _T& folder)
{
    return STRP(folder, 3) + kPS;
}

/**
 * @brief Creates a path out of the given folders.
 * @param folder First folder.
 * @param folders The remaining folders.
 * @return The path, every folder followed by the OS separator.
 */
template <typename _T, typename... _Ty>
[[nodiscard]] std::string makeDir(const _T& folder, const _Ty&... folders)
{
    return makeDir(folder) + makeDir(folders...);
}

/**
 * @brief Creates a path out of the given folders.
 * @param folders The folders.
 * @return The path, every folder followed by the OS separator.
 */
template <typename... _Ty>
[[nodiscard]] std::string makeDirs(const _Ty&... folders)
{
    return makeDir(folders...);
}

// --------------------------------------------------------------------

/**
 * @brief Creates a single directory given a string path.
 * @param dir The directory.
 */
void createDir(const std::string& dir);

/**
 * @brief Creates a set of directories given string paths.
 * @param dir The first directory.
 * @param dirs The remaining directories.
 */
template <typename... _Ty>
inline void createDirs(const std::string& dir, const _Ty&... dirs) {
    createDir(dir);
    (createDir(dirs), ...);
}

// %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

/**
 * @brief Makes a path out of the given folders and creates it.
 * @param folders The folders.
 * @return The path, every folder followed by the OS separator.
 */
template <typename... _Ty>
std::string makeDirsC(const _Ty&... folders)
{
    std::string _folder = makeDir(folders...);
    createDir(_folder);
    return _folder;
}

// -----------------------------------------------------------------------------
//! EOF
// -----------------------------------------------------------------------------
