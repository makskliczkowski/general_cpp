/******************************************************************************
 *
 *  @file src/maths/montecarlo_blocks.hpp
 *  @brief Mean and block-averaged error of correlated Monte Carlo samples.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *
 *  @copyright (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once
#ifndef MONTE_CARLO_BLOCKS_H
#define MONTE_CARLO_BLOCKS_H

#include "../algebra/lin_alg.h"
#include "armadillo"
#include <cstddef>
#include <numeric>
#include <vector>

// #################################################################################################################################

namespace MonteCarlo
{
    // #################################################################################################################################

    template <typename _T = double, typename COLTYPE = arma::Col<_T>>
    void mean(const COLTYPE& _data, _T* _mean, _T* _std = nullptr);

    template <typename _T>
    void mean(const std::vector<_T>& _data, _T* _mean, _T* _std = nullptr);

    // #################################################################################################################################

    template <typename _T = double, typename COLTYPE = arma::Col<_T>>
    void blockmean(const COLTYPE& _data, size_t _blockSize, _T* _mean, _T* _std = nullptr);

    template <typename _T>
    void blockmean(const std::vector<_T>& _data, size_t _blockSize, _T* _mean, _T* _std = nullptr);

    // #################################################################################################################################
};

#endif // !MONTE_CARLO_BLOCKS_H
