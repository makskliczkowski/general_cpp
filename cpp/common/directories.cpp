/******************************************************************************
 *
 *  @file cpp/common/directories.cpp
 *  @brief Directory creation.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#include "../../src/common/flog.h"

/**
 * @brief Creates a single specified directory.
 * @param dir The directory. An empty path or an existing directory is ignored.
 */
void createDir(const std::string& dir)
{
    if (!dir.empty())
    {
        if (fs::exists(dir))
        {
            return;
        }
        fs::create_directories(dir);
        LOGINFO("CREATED: " + dir, LOG_TYPES::INFO, 1);
    }
}

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
