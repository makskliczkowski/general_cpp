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

#include "../algebra/lin_alg.h"
#include "armadillo"
#include <cstddef>
#include <vector>

// #################################################################################################################################

namespace MonteCarlo
{
    // #################################################################################################################################

    /**
    * @brief Mean $\bar{x} = N^{-1} \sum_i x_i$ and sample standard deviation $s = \sqrt{(N-1)^{-1} \sum_i (x_i - \bar{x})^2}$.
    * @param _data samples
    * @param _mean output for the mean
    * @param _std optional output for the sample standard deviation (normalization $N - 1$)
    * @throws std::invalid_argument if _mean is null
    */
    template <typename _T = double, typename COLTYPE = arma::Col<_T>>
    void mean(const COLTYPE& _data, _T* _mean, _T* _std = nullptr);

    /**
    * @brief Mean and sample standard deviation of a std::vector, see the Armadillo overload.
    * @param _data samples
    * @param _mean output for the mean
    * @param _std optional output for the sample standard deviation
    * @throws std::invalid_argument if _mean is null
    */
    template <typename _T>
    void mean(const std::vector<_T>& _data, _T* _mean, _T* _std = nullptr);

    // #################################################################################################################################

    /**
    * @brief Mean and error of the mean from block averages of correlated samples.
    * @details The data are cut into $N_b = \lfloor N / b \rfloor$ blocks of _blockSize $= b$ samples and the
    * trailing samples are dropped. The mean is that of the block averages $\bar{x}_k$, which removes correlations up to the block length.
    * @param _data samples
    * @param _blockSize number of samples per block
    * @param _mean output for the mean
    * @param _std optional output for the sample standard deviation of the block averages (normalization $N_b - 1$)
    * @throws std::invalid_argument if _mean is null
    * @note A zero _blockSize or one larger than the data falls back to mean().
    */
    template <typename _T = double, typename COLTYPE = arma::Col<_T>>
    void blockmean(const COLTYPE& _data, size_t _blockSize, _T* _mean, _T* _std = nullptr);

    /**
    * @brief Block-averaged mean of a std::vector, see the Armadillo overload.
    * @param _data samples
    * @param _blockSize number of samples per block
    * @param _mean output for the mean
    * @param _std optional output for the spread of the block averages
    * @throws std::invalid_argument if _mean is null
    */
    template <typename _T>
    void blockmean(const std::vector<_T>& _data, size_t _blockSize, _T* _mean, _T* _std = nullptr);

    // #################################################################################################################################
};

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
