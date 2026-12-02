/******************************************************************************
 *
 *  @file src/maths/statistical.h
 *  @brief Statistical analysis utilities (binning, means, variances, correlation).
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <iterator>
#include <stdexcept>
#include <vector>

#include "../algebra/lin_alg.h"
#include "vector_statistics.h"

// ######################################################## binning ########################################################

/**
* @brief bin the data to calculate the correlation time approximation, $b_i = \langle x \rangle_{\mathrm{bin}\ i}$
* @param seriesData data to be binned
* @param bins the vector to save the average into
* @param binSize the size of a given single bin
* @throws std::invalid_argument if the data hold fewer than binSize * bins.size() elements
*/
template<typename _T>
inline void binning(const _T& seriesData, _T& bins, uint binSize) {
    if (binSize * bins.size() > seriesData.size())
    {
        throw std::invalid_argument("Cannot create bins of insufficient elements");
    }
    for (int i = 0; i < bins.size(); i++)
    {
        bins[i] = arma::mean(seriesData.subvec(binSize * i, binSize * (i + 1) - 1));
    }
}


// ######################################################## statistical meassures ########################################################

/**
* @brief Approximate the correlation error, $\sqrt{\mathrm{Var}(b) / N_b}$ from the bin averages $b$
* @param bins the bin average of the data
* @returns approximation of a statistical correlation error
*/
template<typename _T>
[[nodiscard]] inline _T correlationError(const arma::Col<_T>& bins) {
    return arma::real(sqrt(arma::var(bins) / bins.size()));
}

namespace StatisticalMeasures
{
    /**
    * @brief Calculate the gaussianity of the samples, $\langle x^2 \rangle / \langle x \rangle^2$.
    * @param _mean the mean of the samples
    * @param _mean2 the mean of the square of the samples
    * @returns the gaussianity of the samples
    */
    [[nodiscard]] inline double gaussianity(double _mean, double _mean2)
    {
        return _mean2 / _mean / _mean;
    }

    /**
    * @brief Calculate the gaussianity of the samples, $\langle |x|^2 \rangle / \langle |x| \rangle^2$.
    * @param _samples the samples to calculate the gaussianity
    * @returns the gaussianity of the samples
    */
    template<typename _T>
    [[nodiscard]] inline double gaussianity(const arma::Col<_T>& _samples)
    {
        auto _abs   = arma::abs(_samples);
        auto _mean  = arma::mean(_abs);
        auto _mean2 = arma::mean(arma::square(_abs));
        return gaussianity(algebra::cast<double>(_mean), algebra::cast<double>(_mean2));
    }

    // ##########################################################################################################################################

    /**
    * @brief Calculate the Binder ratio of the samples, $\langle x^4 \rangle / (3 \langle x^2 \rangle^2)$.
    * @param _mean2 the mean of the square of the samples
    * @param _mean4 the mean of the fourth power of the samples
    * @returns the Binder ratio of the samples
    */
    [[nodiscard]] inline double binder_cumulant(double _mean2, double _mean4)
    {
        return _mean4 / 3.0l / _mean2 / _mean2;
    }

    /**
    * @brief Calculate the Binder ratio of the samples, $\langle x^4 \rangle / (3 \langle x^2 \rangle^2)$.
    * @param _samples the samples to calculate the Binder ratio
    * @returns the Binder ratio of the samples
    */
    template<typename _T>
    [[nodiscard]] inline double binder_cumulant(const arma::Col<_T>& _samples)
    {
        auto _square    = arma::square(_samples);
        auto _mean4     = arma::mean(arma::square(_square));
        auto _mean2     = arma::mean(_square);
        return binder_cumulant(algebra::cast<double>(_mean2), algebra::cast<double>(_mean4));
    }

    // ##########################################################################################################################################

    /**
    * @brief Calculate the kurtosis of the samples, $\mu_4 / \sigma^4$, minus 3 for the Fisher convention.
    * @param _var the variance of the samples, $\sigma^2$
    * @param _skew the fourth central moment of the samples, $\mu_4$
    * @param fisher whether to use the Fisher kurtosis (excess, $\mu_4 / \sigma^4 - 3$) or not
    * @returns the kurtosis of the samples
    */
    [[nodiscard]] inline double kurtosis(double _var, double _skew, bool fisher = true)
    {
        if (fisher)
        {
            return _skew / _var / _var - 3.0;
        }
        return _skew / _var / _var;
    }

    /**
    * @brief Calculate the kurtosis of the samples, $\mu_4 / \sigma^4$ with the population moments, minus 3 for the Fisher convention.
    * @param _samples the samples to calculate the kurtosis
    * @param fisher whether to use the Fisher kurtosis or not
    * @returns the kurtosis of the samples
    */
    template<typename _T>
    [[nodiscard]] inline double kurtosis(const arma::Col<_T>& _samples, bool fisher = true)
    {
        auto _square_x_minus_mu = arma::square(_samples - arma::mean(_samples));
        auto _mean2             = arma::mean(_square_x_minus_mu);
        auto _mean4             = arma::mean(arma::square(_square_x_minus_mu));
        return kurtosis(algebra::cast<double>(_mean2), algebra::cast<double>(_mean4), fisher);
    }

    // ##########################################################################################################################################
} // namespace StatisticalMeasures


// ##########################################################################################################################################

/**
* @brief A histogram class that stores the bin edges and the bin counts
* @details With $N$ edges $a_0 < \ldots < a_{N-1}$ there are $N + 1$ counters. Counter 0 holds the values
* in $(-\infty, a_0)$ and counter $N$ the values in $[a_{N-1}, +\infty)$.
*/
class Histogram
{
    using u64       = unsigned long long;
protected:
    u64 nBins_      = 1;

    arma::vec binEdges_;
    std::vector<u64> binCounts_;

public:

    virtual ~Histogram() = default;
    Histogram()
    {
        binEdges_   =   arma::zeros(this->nBins_);
        binCounts_  =   std::vector<u64>(this->nBins_ + 1, 0);
    }
    explicit Histogram(u64 _N)
        : nBins_(_N)
    {
        binEdges_   =   arma::zeros(_N);
        binCounts_  =   std::vector<u64>(_N + 1, 0);
    }
    Histogram(const std::vector<double>& _edges)
        : nBins_(_edges.size())
    {
        binEdges_   =   arma::conv_to<arma::vec>::from(_edges);
        binCounts_  =   std::vector<u64>(_edges.size() + 1, 0);
    }


    // ######## Setters ########

    // -------------------------

    /**
    * @brief For specified values, set the histogram counts
    * @param _values the values to set the histogram counts
    * @param _setBins if true, the edges are set to a uniform grid between the minimum and the maximum of the values
    */
    template<typename _T>
    void setHistogramCounts(const arma::Col<_T>& _values, bool _setBins = true)

    {
        // get the bin edges - those are determined by the minimum and maximum values
        if (_setBins)
        {
            double _min     = _values.min();
            double _max     = _values.max();
            this->binEdges_ = arma::linspace(_min, _max, (const arma::uword)this->nBins_);
        }

        // get the histogram of counts
        auto _binCounts     = arma::hist(_values, this->binEdges_);
        this->binCounts_    = arma::conv_to<std::vector<u64>>::from(_binCounts);
    }

    template<typename _T>
    void setHistogramCounts(const arma::subview_col<_T>& _values, bool _setBins = true)

    {
        // get the bin edges - those are determined by the minimum and maximum values
        if (_setBins)
        {
            double _min     = _values.min();
            double _max     = _values.max();
            this->binEdges_ = arma::linspace(_min, _max, (const arma::uword)this->nBins_);
        }

        // get the histogram of counts
        auto _binCounts     = arma::hist(_values, this->binEdges_);
        this->binCounts_    = arma::conv_to<std::vector<u64>>::from(_binCounts);
    }

    void setHistogramCounts(const arma::Col<std::complex<double>>& _values, bool _setBins = true)
    {
        // get the bin edges - those are determined by the minimum and maximum values
        arma::Col<double> _valuesr = arma::real(_values);
        this->setHistogramCounts(_valuesr, _setBins);
    }

    void setHistogramCounts(const arma::subview_col<std::complex<double>>& _values, bool _setBins = true)
    {
        // get the bin edges - those are determined by the minimum and maximum values
        arma::Col<double> _valuesr = arma::real(_values);
        this->setHistogramCounts(_valuesr, _setBins);
    }

    // -------------------------

    void setEdges(const arma::Col<double>& _edges)
    {
        this->binEdges_ = _edges;
        this->nBins_    = _edges.n_elem - 1;
    }

    // ######## Getters ########

    [[nodiscard]] const arma::vec& edges()                const
    {
        return this->binEdges_;
    }
    [[nodiscard]] const arma::vec& edgesCol()             const
    {
        return edges();
    }

    // -------------------------

    [[nodiscard]] u64 counts(u64 i)                       const
    {
        return this->binCounts_[i];
    }


    // -------------------------

    [[nodiscard]] arma::Col<u64> countsCol()
    {
        arma::Col<u64> _out(this->binCounts_.size(), arma::fill::zeros);
        for (u64 i = 0; i < this->binCounts_.size(); i++)
        {
            _out(i) = this->binCounts_[i];
        }
        return _out;
    }

    // ######## Binning ########

    /**
    * @brief Calculate the interquartile range of the data, $Q_3 - Q_1$
    * @details The quartiles are the medians of the lower and the upper half of the data, which must be sorted.
    * @param _data the data to calculate the interquartile range
    * @returns the interquartile range
    */
    [[nodiscard]] static double iqr(const arma::Col<double>& _data)
    {
        u64 _nobs   = _data.n_elem;
        u64 _mid    = _nobs / 2;
        double _q1  = arma::median(_data.subvec(0, _mid));
        double _q3  = arma::median(_data.subvec(_mid, _nobs - 1));
        return _q3 - _q1;
    }

    // -------------------------

    /**
    * @brief Calculate the number of bins using the Freedman-Diaconis rule, $\lceil (\max - \min) / h \rceil$ with $h = 2\,\mathrm{IQR} / n^{1/3}$
    * @param _nobs the number of observations
    * @param _iqr the interquartile range
    * @param _max the maximum value
    * @param _min the minimum value
    * @returns the number of bins
    */
    [[nodiscard]] static u64 freedman_diaconis_rule(u64 _nobs, double _iqr, double _max, double _min = 0)
    {
        double h = (2.0 * _iqr / std::pow(_nobs, 1.0 / 3.0));
        return (u64)std::ceil((_max - _min) / h);
    }

    // ######## Setters ########

    virtual void reset()
    {
        this->binEdges_.zeros();
        std::fill(this->binCounts_.begin(), this->binCounts_.end(), 0);
    }

    virtual void reset(u64 _N)
    {
        nBins_      =   _N;
        binEdges_   =   arma::zeros(_N);
        binCounts_  =   std::vector<u64>(_N + 1, 0);
    }

    // -------------------------

    /**
    * @brief Create a uniform distribution of the bins, $a_i = \min + i\,|\max - \min| / N$
    * @param _max the maximum value
    * @param _min the minimum value
    */
    void uniform(long double _max, long double _min = 0)
    {
        const long double binWidth = std::fabs(_max - _min) / this->nBins_;

        // create the bin edges
        for (u64 i = 0; i < this->nBins_; i++)
        {
            this->binEdges_(i) = _min + i * binWidth;
        }
    }

    /**
    * @brief Create a logarithmic distribution of the bins
    * @details The exponents of the limits are rounded away from zero to integers and the edges are
    * spaced uniformly in the exponent, $a_i = b^{e_\mathrm{min} + i (e_\mathrm{max} - e_\mathrm{min}) / N}$.
    * @param _max the maximum value
    * @param _min the minimum value
    * @param base the base of the logarithm
    */
    void uniformLog(long double _max, long double _min = 1e-5, int base = 10)
    {
        auto _maxin = _max;
        auto _minin = _min;

        if (base == 10)
        {
            _maxin = _max >= 1 ? std::ceil(std::log10(_max)) : std::floor(std::log10(_max));
            _minin = _min >= 1 ? std::ceil(std::log10(_min)) : std::floor(std::log10(_min));
        }
        else if (base == 2)
        {
            _maxin = _max >= 1 ? std::ceil(std::log2(_max)) : std::floor(std::log2(_max));
            _minin = _min >= 1 ? std::ceil(std::log2(_min)) : std::floor(std::log2(_min));
        }
        else
        {
            _maxin = _max >= 1 ? std::ceil(std::log(_max)) : std::floor(std::log(_max));
            _minin = _min >= 1 ? std::ceil(std::log(_min)) : std::floor(std::log(_min));
        }
        auto _edges = arma::logspace(_minin, _maxin, this->nBins_ + 1);

        // create the bin edges
        this->binEdges_ = _edges.head(this->nBins_);
    }

    // ######## Methods ########

    /**
    * @brief Append a value to the histogram and return the bin index.
    * @param _value the value to append
    * @returns the bin index
    */
    u64 append(long double _value)
    {
        if (_value < this->binEdges_(0))
        {
            // first bin counts values in [-INF, a0)
            ++binCounts_[0];
            return 0;
        }
        else if (_value >= this->binEdges_(this->nBins_ - 1))
        {
            // last bin counts values in [aN-1, +INF)
            ++binCounts_[this->nBins_];
            return nBins_;
        }

        const auto break_it = std::lower_bound(this->binEdges_.begin(), this->binEdges_.end(), _value);
        const auto _binIdx  = std::distance(this->binEdges_.begin(), break_it) + 1;
        ++this->binCounts_[_binIdx];
        return _binIdx;
    }

    // -------------------------

    /**
    * @brief Merge two histograms together. The histograms must have the same bin sizes
    * @param _hist the histogram to merge
    * @throws std::invalid_argument if the numbers of bins differ
    */
    void merge(const Histogram& _hist)
    {
        if (this->nBins_ != _hist.nBins_)
        {
            throw std::invalid_argument("Cannot merge histograms of different bin sizes");
        }

        // merge the bin counts
        for (u64 i = 0; i <= this->nBins_; i++)
        {
            this->binCounts_[i] += _hist.binCounts_[i];
        }
    }

    // -------------------------

    void merge( Histogram& _hist)
    {
        if (this->nBins_ != _hist.nBins_)
        {
            throw std::invalid_argument("Cannot merge histograms of different bin sizes");
        }

        // merge the bin counts
        for (u64 i = 0; i <= this->nBins_; i++)
        {
            this->binCounts_[i] += _hist.counts(i);
        }
    }

};

/**
* @brief Additional properties for the histogram class, adding the bin averages
* This class allows one to have a function f(x) averaged over the bins
* The bins are intervals for the x values, and the binAverages are the average of the function over the bin
* and counts obtained from the number of times the function was evaluated in the bin
*/
template< typename _T>
class HistogramAverage : public Histogram
{
    using u64 = unsigned long long;
protected:
    arma::Col<_T> binAverages_;

public:

    ~HistogramAverage() = default;
    HistogramAverage()
    {
        binAverages_ = arma::Col<_T>(this->nBins_ + 1, arma::fill::zeros);
    }
    explicit HistogramAverage(u64 _N)
        : Histogram(_N)
    {
        binAverages_ = arma::Col<_T>(_N + 1, arma::fill::zeros);
    }
    HistogramAverage(const std::vector<double>& _edges)
        : Histogram(_edges)
    {
        binAverages_ = arma::Col<_T>(_edges.size() + 1, arma::fill::zeros);
    }

    // ######## Getters ########

    [[nodiscard]] const arma::Col<_T>& averages()         const
    {
        return this->binAverages_;
    }
    [[nodiscard]] _T averages(u64 i)                      const
    {
        return this->binAverages_[i];
    }

    // -------------------------

    /**
    * @brief Get the average of the function over the bins, $\bar{f}_i = S_i / n_i$. Normalized by the number of counts in the bin
    * as the values are summed over in the bin.
    * @param _isTypical if true, return the typical value $e^{\bar{f}_i}$, as the averages hold logarithms
    */
    [[nodiscard]] arma::Col<_T> averages_av(bool _isTypical = false)
    {
        arma::Col<_T> _out = this->binAverages_;

        // normalize by the number of counts in the bin
        for (u64 i = 0; i <= this->nBins_; i++)
        {
            if (this->binCounts_[i] != 0)
            {
                _out(i) /= (long double)this->binCounts_[i];
            }
        }
        // if the average shall hold a typical value, then exponentiate the average as the
        // average is of the logarithms
        if (_isTypical)
        {
            return arma::exp(_out);
        }
        return _out;
    }

    // ######## Setters ########

    void reset() override final
    {
        Histogram::reset();
        this->binAverages_.zeros();
    };

    // -------------------------

    void reset(u64 _N) override final
    {
        Histogram::reset(_N);
        binAverages_ = arma::Col<_T>(_N + 1, arma::fill::zeros);
    }

    // -------------------------

    void average()
    {
        for (u64 i = 0; i <= this->nBins_; i++)
        {
            if (this->binCounts_[i] != 0)
            {
                this->binAverages_(i) /= this->binCounts_[i];
            }
        }
    }

    // ######## Methods ########

    /**
    * @brief Append a value and add the element to the sum of its bin.
    * @param _value the value that selects the bin
    * @param _element the element added to the bin sum
    * @returns the bin index
    */
    u64 append(long double _value, const _T _element)
    {
        // get the index of the bin
        auto _binIdx = Histogram::append(_value);
        // add the element to the bin average
        this->binAverages_(_binIdx) += _element;
        return _binIdx;
    }

    // ##########################################################################################################################################

    /**
    * @brief Merge two histograms together. The histograms must have the same bin sizes
    * @param _hist the histogram to merge
    * @throws std::invalid_argument if the numbers of bins differ
    */
    void merge (const HistogramAverage<_T>& _hist)
    {
        Histogram::merge(_hist);
        this->binAverages_ += _hist.binAverages_;
    }

};

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
