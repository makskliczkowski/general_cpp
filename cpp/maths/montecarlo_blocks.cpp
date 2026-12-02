/******************************************************************************
 *
 *  @file cpp/maths/montecarlo_blocks.cpp
 *  @brief Mean and block-averaged error of correlated Monte Carlo samples.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#include "../../src/maths/montecarlo_blocks.hpp"
#include "../../src/common.h"
#include <cmath>
#include <complex>
#include <numeric>
#include <stdexcept>

// ##########################################################################################################################################

namespace MonteCarlo
{
    // #################################################################################################################################

    /**
    @brief Mean calculation for Monte Carlo data.
        Calculates the mean and standard deviation of the given data.
    @param _data Data to be analyzed.
    @param _mean Pointer to store the calculated mean value.
    @param _std (Optional) Pointer to store the calculated standard deviation.
    */
    template <typename _T, typename COLTYPE>
    void mean(const COLTYPE& _data, _T* _mean, _T* _std)
    {
        if (!_mean)
        {
            throw std::invalid_argument("Invalid mean pointer for mean calculation.");
        }
        *_mean = algebra::cast<_T>(arma::mean(_data));
        if (_std)
        {
            *_std = algebra::cast<_T>(arma::stddev(_data, 0)); // Use sample standard deviation
        }
    }

    // template instantiation
    template void mean(const arma::Col<double>&, double*, double*);
    template void mean(const arma::Col<float>&, float*, float*);
    template void mean(const arma::Col<std::complex<double>>&, std::complex<double>*, std::complex<double>*);
    // arma subview
    template void mean(const arma::subview_col<double>&, double*, double*);
    template void mean(const arma::subview_col<float>&, float*, float*);
    template void mean(const arma::subview_col<std::complex<double>>&, std::complex<double>*, std::complex<double>*);

    // specialization for std::vector
    template <typename _T>
    void mean(const std::vector<_T>& _data, _T* _mean, _T* _std)
    {
        if (!_mean)
        {
            throw std::invalid_argument("Invalid mean pointer for mean calculation.");
        }

        *_mean = algebra::cast<_T>(std::accumulate(_data.begin(), _data.end(), _T(0.0)) / (double)_data.size());
        if (_std)
        {
            _T _m = *_mean;
            *_std = algebra::cast<_T>(std::sqrt(std::accumulate(_data.begin(), _data.end(), _T(0.0), [_m](auto _sum, auto _val) { return _sum + (_val - _m) * (_val - _m); }) / double(_data.size() - 1)));
        }
    }

    // template instantiation
    template void mean(const std::vector<double>&, double*, double*);
    template void mean(const std::vector<float>&, float*, float*);
    template void mean(const std::vector<std::complex<double>>&, std::complex<double>*, std::complex<double>*);

    // #################################################################################################################################

    /**
    @brief Block mean calculation for correlated Monte Carlo data.
        Calculates the mean and standard deviation using block averaging.

    @param _data Data to be analyzed.
    @param _blockSize Size of each block.
    @param _mean Pointer to store the calculated mean value.
    @param _std (Optional) Pointer to store the calculated standard deviation.
    @throws std::invalid_argument If block size is larger than the data size.
    */
    template <typename _T, typename COLTYPE>
    void blockmean(const COLTYPE& _data, size_t _blockSize, _T* _mean, _T* _std)
    {
        if (!_mean)
        {
            throw std::invalid_argument("Invalid mean pointer for block mean calculation.");
        }

        // Check for valid block size
        if (_blockSize == 0 || _data.n_elem < _blockSize)
        {
            return MonteCarlo::mean(_data, _mean, _std);
        }

        // Calculate the number of blocks
        const size_t _nBlocks = _data.n_elem / _blockSize;

        // Reshape data into blocks and calculate block means
        arma::Mat<_T> reshapedData  = arma::reshape(_data.head(_nBlocks * _blockSize), _blockSize, _nBlocks);
        arma::Col<_T> blockMeans    = arma::mean(reshapedData, 0).t();

        // Calculate the overall mean
        *_mean = algebra::cast<_T>(arma::mean(blockMeans));

        // Calculate the standard deviation of block means, if requested
        if (_std)
        {
            *_std = algebra::cast<_T>(arma::stddev(blockMeans, 0)); // Use sample standard deviation
        }
    }

    // template instantiation
    template void blockmean(const arma::Col<double>&, size_t, double*, double*);
    template void blockmean(const arma::Col<float>&, size_t, float*, float*);
    template void blockmean(const arma::Col<std::complex<double>>&, size_t, std::complex<double>*, std::complex<double>*);
    // arma subview
    template void blockmean(const arma::subview_col<double>&, size_t, double*, double*);
    template void blockmean(const arma::subview_col<float>&, size_t, float*, float*);
    template void blockmean(const arma::subview_col<std::complex<double>>&, size_t, std::complex<double>*, std::complex<double>*);

    // specialization for std::vector
    template <typename _T>
    void blockmean(const std::vector<_T>& _data, size_t _blockSize, _T* _mean, _T* _std)
    {
        if (_blockSize == 0 || _data.size() < _blockSize)
        {
            return MonteCarlo::mean(_data, _mean, _std);
        }

        if (!_mean)
        {
            throw std::invalid_argument("Invalid mean pointer for block mean calculation.");
        }

        const double invBlockSize   = 1.0 / (double)_blockSize;
        size_t _nBlocks             = (double)_data.size() * invBlockSize;

        // Check for valid block size
        if (_nBlocks == 0)
        {
            *_mean = 0.0;
            return;
        }


        _T sumBlockMeans        = 0.0;
        _T sumSquareBlockMeans  = 0.0;
        // Reshape data into blocks and calculate block means
        for (size_t i = 0; i < _nBlocks; ++i)
        {
            const auto blockBegin   = _data.begin() + i * _blockSize;
            const auto blockEnd     = blockBegin + _blockSize;
            _T blockMean            = std::accumulate(blockBegin, blockEnd, _T(0.0)) * invBlockSize;
            sumBlockMeans           += blockMean;
            sumSquareBlockMeans     += blockMean * blockMean;
        }

        *_mean = sumBlockMeans / (double)_nBlocks;          // Calculate the overall mean
        // Calculate the sample standard deviation of block means (as the arma overload), if requested
        if (_std)
        {
            _T _var = _nBlocks > 1 ? (sumSquareBlockMeans - (double)_nBlocks * (*_mean) * (*_mean)) / (double)(_nBlocks - 1) : _T(0.0);
            *_std   = std::sqrt(_var);
        }
    }

    // template instantiation
    template void blockmean(const std::vector<double>&, size_t, double*, double*);
    template void blockmean(const std::vector<float>&, size_t, float*, float*);
    template void blockmean(const std::vector<std::complex<double>>&, size_t, std::complex<double>*, std::complex<double>*);

    // #################################################################################################################################
};

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
