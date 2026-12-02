/******************************************************************************
 *
 *  @file src/common/containers.h
 *  @brief Aggregator of the container utilities in src/common/containers/.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @details Include a single header from containers/ when only one concept is
 *  needed. The vector statistics live in maths/vector_statistics.h.
 *
 *  @copyright (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

#include <unordered_map>
#include <functional>
#include <algorithm>
#include <tuple>
#include <memory>
#include <string>
#include <vector>
#include <stdexcept>
#include <complex>

// -----------------------------------------------------------------------------
#include "../third_party/dynamic_bitset.hpp"
#include "../algebra/generalized_matrix.h"
#include "../maths/maths.h"
#include "../maths/vector_statistics.h"

// -----------------------------------------------------------------------------
#include "containers/zip.h"
#include "containers/vector_convert.h"
#include "containers/vector_arma.h"
#include "containers/vector_init.h"
#include "containers/vector_math.h"
#include "containers/vector_sort.h"
#include "containers/states.h"
#include "containers/data_container.h"

// -----------------------------------------------------------------------------
//! EOF
// -----------------------------------------------------------------------------
