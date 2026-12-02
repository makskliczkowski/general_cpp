/******************************************************************************
 *
 *  @file src/algebra/lin_alg.h
 *  @brief Linear algebra aliases, concepts and helper functions using Armadillo.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @details Armadillo matrices are stored column-major. Based on:
 *  Conrad Sanderson and Ryan Curtin, Armadillo: a template-based C++ library
 *  for linear algebra, Journal of Open Source Software 1(2), 26, 2016.
 *
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

#include <complex>
#include <concepts>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

using uint = unsigned int;
// ################################################ INCLUDE FROM ARMADILLO ###############################################

// All backend (Armadillo / BLAS / HDF5 / MKL) configuration is centralized in
// backend_config.h and driven by the build system, rather than hardcoded here.
#include "backend_config.h"
// #######################################################################################################################

using u64 = arma::u64;

template<class T>
using v_mat_1d = std::vector<arma::Mat<T>>;                         // 1d matrix vector
template<class T>
using v_mat = v_mat_1d<T>;                                          // 1d matrix vector

// matrix base class concepts

template<typename _T>
concept HasMatrixType = std::is_same_v<_T, arma::Mat<double>>               ||
    std::is_same_v<_T, arma::Mat<std::complex<double>>>                     ||
    std::is_same_v<_T, arma::SpMat<double>>                                 ||
    std::is_same_v<_T, arma::SpMat<std::complex<double>>>                   ||
    std::is_same_v<_T, arma::subview<double>>                               ||
    std::is_same_v<_T, arma::subview<std::complex<double>>>                 ||
    std::is_same_v<_T, arma::subview_cols<double>>                          ||
    std::is_same_v<_T, arma::subview_cols<std::complex<double>>>            ||
    std::is_same_v<_T, arma::subview_cube<double>>                          ||
    std::is_same_v<_T, arma::subview_cube<std::complex<double>>>;

template<typename _T2, typename _T>
concept HasColType = std::is_same_v<_T, arma::Col<_T2>>                     ||
    std::is_same_v<_T, arma::subview_col<_T2>>;

template<typename _T2, typename _T>
concept HasRowType = std::is_same_v<_T, arma::Row<_T2>>                     ||
    std::is_same_v<_T, arma::subview_row<_T2>>;

template<typename _T>
concept HasArmaVectorType = std::is_same_v<_T, arma::Col<double>>           ||
    std::is_same_v<_T, arma::Col<std::complex<double>>>                     ||
    std::is_same_v<_T, arma::Col<u64>>                                      ||
    std::is_same_v<_T, arma::subview_col<double>>                           ||
    std::is_same_v<_T, arma::subview_col<std::complex<double>>>             ||
    std::is_same_v<_T, arma::subview_col<u64>>                              ||
    std::is_same_v<_T, arma::Row<double>>                                   ||
    std::is_same_v<_T, arma::Row<std::complex<double>>>                     ||
    std::is_same_v<_T, arma::Row<u64>>                                      ||
    std::is_same_v<_T, arma::subview_row<double>>                           ||
    std::is_same_v<_T, arma::subview_row<std::complex<double>>>             ||
    std::is_same_v<_T, arma::subview_row<u64>>;

// #######################################################################################################################

template<class _T>
struct inner_type
{
    using type = _T;
};

template<class T>
    requires requires { typename T::value_type; }
struct inner_type<T>
    : inner_type<typename T::value_type> {};

template<class T>
using inner_elem_type_t = typename T::elem_type;

template<class T>
using inner_type_t = typename inner_type<T>::type;


// ############################################# DEFINITIONS FROM ARMADILLO #############################################

// types

using CCOL                                          = arma::Col<std::complex<double>>;
using CMAT                                          = arma::Mat<std::complex<double>>;
using DCOL                                          = arma::Col<double>;
using DMAT                                          = arma::Mat<double>;

// template types

template <typename _T>
using COL                                           = arma::Col<_T>;
template <typename _T>
using MAT                                           = arma::Mat<_T>;

// #######################################################################################################################

template<typename _T, typename MatType = arma::Mat<_T>>
class VMAT
{
private:
    std::vector<MatType> mats_;

public:
    // Constructor
    VMAT() = default;

    template <typename _ft>
    VMAT(const arma::uword in_z, const arma::uword in_n_rows, const arma::uword in_n_cols, const arma::fill::fill_class<_ft>& f)
    {
        this->mats_ = std::vector <arma::Mat<_T>>(in_z, arma::Mat<_T>(in_n_rows, in_n_cols, f));
    };

    template <typename _ft>
    VMAT(const arma::uword in_z, const arma::uword in_n_rows, const arma::uword in_n_cols, const arma::fill::fill_class<_ft>& f, _T _mult)
    {
        this->mats_ = std::vector<arma::Mat<_T>>(in_z, _mult * arma::Mat<_T>(in_n_rows, in_n_cols, f));
    };

    // Constructor taking a vector of matrices
    VMAT(const std::vector<MatType>& _mats) : mats_(_mats)
    {
    }

    // Copy constructor
    VMAT(const VMAT<_T>& other) : mats_(other.mats_)
    {
    }

    // Move constructor
    VMAT(VMAT<_T>&& other) noexcept : mats_(std::move(other.mats_))
    {
    }

    // Destructor
    ~VMAT() = default;

    // #######################################################################################################################

    // Copy assignment operator
    template<typename _T2, typename _MatType2>
    VMAT<typename std::common_type<_T, _T2>>& operator=(const VMAT<_T2, _MatType2>& other)
    {
        if (this != &other)
        {
            this->mats_ = other.mats_;
        }
        return *this;
    }

    // Move assignment operator
    template<typename _T2, typename _MatType2>
    VMAT<typename std::common_type<_T, _T2>::type, arma::Mat<typename std::common_type<_T, _T2>::type>>&
    // No const here, as we are moving
    operator=(VMAT<_T2, _MatType2>&& other) noexcept
    {
        if (this != &other)
        {
            this->mats_ = std::move(other.mats_); // Move the internal mats_ from other
        }
        return *this;
    }

    // #######################################################################################################################

    // ############ GETTERS ############

    // Get the matrix at index i
    [[nodiscard]] const MatType& matrix(const arma::uword index) const
    {
        if (index >= mats_.size())
        {
            // Handle index out of range
            throw std::out_of_range("Index out of range");
        }
        return mats_[index];
    }

    // Get the number of matrices in the container
    [[nodiscard]] size_t size() const
    {
        return mats_.size();
    }

    auto row(const arma::uword in_z, const arma::uword in_n_rows)
    {
        return this->mats_[in_z].row(in_n_rows);
    }

    auto col(const arma::uword in_z, const arma::uword in_n_cols)
    {
        return this->mats_[in_z].col(in_n_cols);
    }

    // ############# GETTERS #############

    _T get(const arma::uword in_z, const arma::uword in_n_rows, const arma::uword in_n_cols)
    {
        return (this->mats_[in_z])(in_n_rows, in_n_cols);
    }

    // ############# SETTERS #############

    // Add a matrix to the container
    void add(const MatType& matrix)
    {
        mats_.push_back(matrix);
    }

    void set(const arma::uword in_z, const arma::uword in_n_rows, const arma::uword in_n_cols, const _T val)
    {
        (this->mats_[in_z])(in_n_rows, in_n_cols) = val;
    }

    void add(const arma::uword in_z, const arma::uword in_n_rows, const arma::uword in_n_cols, const _T val)
    {
        (this->mats_[in_z])(in_n_rows, in_n_cols) += val;
    }

    void divide(const arma::uword in_z, const arma::uword in_n_rows, const arma::uword in_n_cols, const double val)
    {
        (this->mats_[in_z])(in_n_rows, in_n_cols) /= val;
    }

    void multiply(const arma::uword in_z, const arma::uword in_n_rows, const arma::uword in_n_cols, const double val)
    {
        (this->mats_[in_z])(in_n_rows, in_n_cols) *= val;
    }

    // ############ OPERATORS ############

    // Get the matrix at index i
    MatType& operator[](size_t index)
    {
        return mats_[index];
    }

    //const MatType& operator[](size_t index) const {
    //  return mats_[index];
    //}

    _T& operator()(const arma::uword in_z, const arma::uword in_n_rows, const arma::uword in_n_cols)
    {
        return this->mats_[in_z](in_n_rows, in_n_cols);
    }

    const _T& operator()(const arma::uword in_z, const arma::uword in_n_rows, const arma::uword in_n_cols) const
    {
        return this->mats_[in_z](in_n_rows, in_n_cols);
    }

    // ############ ITERATORS ############

    // Iterator support
    using iterator          = typename std::vector<MatType>::iterator;
    using const_iterator    = typename std::vector<MatType>::const_iterator;

    iterator begin()
    {
        return mats_.begin();
    }

    iterator end()
    {
        return mats_.end();
    }

    const_iterator begin() const
    {
        return mats_.begin();
    }

    const_iterator end() const
    {
        return mats_.end();
    }

    // ############# PROPERTIES #############

    [[nodiscard]] size_t n_rows(size_t i) const
    {
        return mats_[i].n_rows;
    }

    [[nodiscard]] size_t n_cols(size_t i) const
    {
        return mats_[i].n_cols;
    }

};

// #######################################################################################################################

// ##################################################### A L G E B R A ###################################################

// #######################################################################################################################

#include "../maths/maths.h"
#include "../common/files.h"

namespace algebra
{
    // Element-type conversion between real and complex Armadillo containers (complex -> real keeps the real part).

    // Armadillo columns
    template <typename _T>
    [[nodiscard]] inline auto cast(const arma::Col<double>& x)                      -> arma::Col<_T>                    { return x; };
    template <>
    [[nodiscard]] inline auto cast<std::complex<double>>(const arma::Col<double>& x)-> arma::Col<std::complex<double>>  { return x + std::complex<double>(0, 1) * arma::zeros(x.n_rows); };
    template <typename _T>
    [[nodiscard]] inline auto cast(const arma::Col<std::complex<double>>& x)        -> arma::Col<_T>                    { return x; };
    template <>
    [[nodiscard]] inline auto cast<double>(const arma::Col<std::complex<double>>& x)-> arma::Col<double>                { return arma::real(x); };

    // Armadillo matrices
    template <typename _T>
    [[nodiscard]] inline auto cast(const arma::Mat<double>& x)                      -> arma::Mat<_T>                    { return x; };
    template <>
    [[nodiscard]] inline auto cast<std::complex<double>>(const arma::Mat<double>& x)-> arma::Mat<std::complex<double>>  { return x + std::complex<double>(0, 1) * arma::zeros(x.n_rows, x.n_cols); };
    template <typename _T>
    [[nodiscard]] inline auto cast(const arma::Mat<std::complex<double>>& x)        -> arma::Mat<_T>                    { return x; };
    template <>
    [[nodiscard]] inline auto cast<double>(const arma::Mat<std::complex<double>>& x)-> arma::Mat<double>                { return arma::real(x); };

    template <typename _T>
    [[nodiscard]] inline auto cast(const arma::SpMat<double>& x)                    -> arma::SpMat<_T>                  { return x; };
    template <>
    [[nodiscard]] inline auto cast<std::complex<double>>(const arma::SpMat<double>& x) -> arma::SpMat<std::complex<double>>{ return x + std::complex<double>(0, 1) * arma::SpMat<double>(); };
    template <typename _T>
    [[nodiscard]] inline auto cast(const arma::SpMat<std::complex<double>>& x)      -> arma::SpMat<_T>                  { return x; };
    template <>
    [[nodiscard]] inline auto cast<double>(const arma::SpMat<std::complex<double>>& x) -> arma::SpMat<double>           { return arma::real(x); };

    // #################################################################################################################################################

    /**
    * @brief Transforms a state vector to a new basis using a matrix (the product matrix * vector).
    *
    * @tparam _MatType Matrix type, satisfies HasMatrixType (column-major Armadillo matrix, n x n).
    * @tparam _VecType Armadillo vector type (HasArmaVectorType) or std::vector, of length n.
    *
    * @param unitaryMatrix The matrix used for the basis transformation.
    * @param stateVector The state vector to be transformed.
    *
    * @return The transformed vector. Equal element types give the plain product. Otherwise
    *         the product is formed in the common type and converted back to the type of the input vector.
    *         A std::vector input gives a std::vector of the common type.
    */
    template <typename _MatType, typename _VecType>
        requires HasMatrixType<_MatType> && (HasArmaVectorType<_VecType> || std::is_same_v<_VecType, std::vector<typename _VecType::value_type>>)
    [[nodiscard]] inline auto change_basis(const _MatType& unitaryMatrix, const _VecType& stateVector)
    {

        using VecElemType   = typename _VecType::value_type;
        using MatElemType   = typename _MatType::elem_type;
        using CommonType    = typename std::common_type<VecElemType, MatElemType>::type;

        if constexpr (std::is_same_v<VecElemType, MatElemType>)
        {
            return unitaryMatrix * stateVector;
        }
        else if constexpr (HasArmaVectorType<_VecType>)
        {
            if constexpr (std::is_same_v<_VecType, arma::Col<CommonType>> || std::is_same_v<_VecType, arma::Row<CommonType>>)
            {
                return unitaryMatrix * stateVector;
            }
            else
            {
                arma::Col<CommonType> transformedVec = unitaryMatrix * arma::conv_to<arma::Col<CommonType>>::from(stateVector);
                return arma::conv_to<_VecType>::from(transformedVec);
            }
        }
        else if constexpr (std::is_same_v<_VecType, std::vector<VecElemType>>)
        {
            arma::Col<CommonType> armaVec(stateVector.data(), stateVector.size(), false, true);
            arma::Col<CommonType> transformedVec = unitaryMatrix * armaVec;
            return std::vector<CommonType>(transformedVec.begin(), transformedVec.end());
        }
    }

    /**
    * @brief Changes the basis of a matrix A with a matrix U (n x n, column-major).
    *
    * @tparam _MatType1 Type of U, satisfies HasMatrixType.
    * @tparam _MatType2 Type of A, satisfies HasMatrixType.
    * @param unitaryMatrix The matrix U.
    * @param matrix The matrix A (n x n).
    * @param back If false, returns U * A * U^T. If true, returns U^T * A * U.
    * @return The transformed n x n matrix. Different element types are converted to their common type first.
    */
    template <typename _MatType1, typename _MatType2 = _MatType1>
        requires HasMatrixType<_MatType1> && HasMatrixType<_MatType2>
    [[nodiscard]] inline arma::Mat<typename std::common_type<typename _MatType1::elem_type, typename _MatType2::elem_type>::type>
    change_basis_matrix(const _MatType1& unitaryMatrix, const _MatType2& matrix, bool back = false)
    {
        using MatElemType1  = typename _MatType1::elem_type;
        using MatElemType2  = typename _MatType2::elem_type;
        using CommonType    = typename std::common_type<MatElemType1, MatElemType2>::type;

        // if are the same inner types
        if constexpr (std::is_same<MatElemType1, MatElemType2>::value)
        {
            if(!back)
            {
                return (unitaryMatrix * matrix) * unitaryMatrix.t();
            }
            else
            {
                return (unitaryMatrix.t() * matrix) * unitaryMatrix;
            }
        }
        else
        {
            if(!back)
            {
                return (unitaryMatrix * arma::conv_to<arma::Mat<CommonType>>::from(matrix)) * unitaryMatrix.t();
            }
            return (unitaryMatrix.t() * arma::conv_to<arma::Mat<CommonType>>::from(matrix)) * unitaryMatrix;
        }
    }

    // #################################################################################################################################################


#include "matmul.h"
#include "solvers/solvers.h"
#include "ode.h"
#include "pfaffian.h"
#include "udt.h"
#include "many_body.h"


// dynamic bitset
#include "../common/str.h"
#include "../common/directories.h"

// ###################################################### S A V E R ######################################################

namespace algebra_io
{
    // File format chosen from the file extension.
    enum class FileFormat
    {
        HDF5,       // ".h5"
        Binary,     // ".bin"
        Text,       // ".txt", ".dat"
        Unknown
    };

    /**
    * @brief Selects the file format from the extension of a file name.
    * @param file File name.
    * @return The format, or FileFormat::Unknown if the extension is not known.
    */
    [[nodiscard]] inline FileFormat fileFormat(const std::string& file)
    {
        if(file.ends_with(".h5"))
        {
            return FileFormat::HDF5;
        }
        if(file.ends_with(".bin"))
        {
            return FileFormat::Binary;
        }
        if(file.ends_with(".txt") || file.ends_with(".dat"))
        {
            return FileFormat::Text;
        }
        return FileFormat::Unknown;
    }

    /**
    * @brief Writes an Armadillo object to path + file. The format follows the extension (see fileFormat).
    * @param path Directory of the file. It is created if it does not exist.
    * @param file File name.
    * @param toSave Object to save (Armadillo column-major layout).
    * @param db Dataset name for HDF5 files.
    * @param app Append to the file if true, otherwise overwrite.
    * @return True if the file was written, false otherwise (also for an unknown extension).
    */
    template <typename _M>
    inline bool save(const std::string& path, const std::string& file, const _M& toSave, const std::string& db, bool app)
    {
        createDir(path);
        bool isSaved = false;
        switch (fileFormat(file))
        {
        case FileFormat::HDF5:
            isSaved = app ? toSave.save(arma::hdf5_name(path + file, db, arma::hdf5_opts::append))
                          : toSave.save(arma::hdf5_name(path + file, db));
            break;
        case FileFormat::Binary:
            isSaved = toSave.save(path + file);
            break;
        case FileFormat::Text:
            if(!app)
            {
                isSaved = toSave.save(path + file, arma::arma_ascii);
            }
            else
            {
                std::ofstream out(path + file, std::ios::app);
                isSaved = out.is_open();
                out << toSave;
            }
            break;
        case FileFormat::Unknown:
            break;
        }
        std::cout << "\t\t\t\tSaved: " << path + file << " with db: " << db << std::endl;
        return isSaved;
    }

    /**
    * @brief Reads an Armadillo object from path + file. The format follows the extension (see fileFormat).
    * @param path Directory of the file. It is created if it does not exist.
    * @param file File name.
    * @param toSet Object to fill.
    * @param db Dataset name for HDF5 files.
    * @return True if the extension is known and the load was started, false otherwise.
    */
    template <typename _M>
    inline bool load(const std::string& path, const std::string& file, _M& toSet, const std::string& db)
    {
        createDir(path);
        switch (fileFormat(file))
        {
        case FileFormat::HDF5:
            toSet.load(arma::hdf5_name(path + file, db));
            return true;
        case FileFormat::Binary:
            toSet.load(path + file);
            return true;
        case FileFormat::Text:
            toSet.load(path + file, arma::arma_ascii);
            return true;
        case FileFormat::Unknown:
            break;
        }
        return false;
    }
};

/**
* @brief Saves a matrix (or subview) to a binary, text or HDF5 file chosen by the extension of the file name.
* @tparam _T Matrix type, satisfies HasMatrixType (column-major layout).
* @param _path Path to the directory where the file will be saved.
* @param _file Name of the file to save the matrix to (".h5", ".bin", ".txt" or ".dat").
* @param _toSave Matrix or subview to save.
* @param _db Name of the dataset in the HDF5 file (default is "weights").
* @param _app Append to the file if true, otherwise overwrite (default is false).
* @return True if the file was saved successfully, false otherwise.
*/
template <typename _T>
requires HasMatrixType<_T>
inline bool saveAlgebraic(const std::string& _path, const std::string& _file, const _T& _toSave, const std::string& _db = "weights", bool _app = false)
{
    // Copy the subview to a new matrix if it is a subview, otherwise use the original matrix as-is (no copy)
    if constexpr(arma::is_subview<_T>::value || arma::is_subview_cols<_T>::value)
    {
        return algebra_io::save(_path, _file, arma::Mat<typename _T::elem_type>(_toSave), _db, _app);
    }
    else
    {
        return algebra_io::save(_path, _file, _toSave, _db, _app);
    }
}

/**
* @brief Saves a vector (or vector subview) to a binary, text or HDF5 file chosen by the extension of the file name.
* @tparam _T Vector type, satisfies HasArmaVectorType. A vector subview is saved as a column.
* @param _path Path to the directory where the file will be saved.
* @param _file Name of the file to save the vector to (".h5", ".bin", ".txt" or ".dat").
* @param _toSaver Vector or subview to save.
* @param _db Name of the dataset in the HDF5 file (default is "weights").
* @param _app Append to the file if true, otherwise overwrite (default is false).
* @return True if the file was saved successfully, false otherwise.
*/
template<typename _T>
    requires HasArmaVectorType<_T>
inline bool saveAlgebraic(const std::string& _path, const std::string& _file, const _T& _toSaver, const std::string& _db = "weights", bool _app = false)
{
    using _Tp       = typename _T::elem_type;
    auto _toSave    = (std::is_same_v<_T, arma::subview_row<_Tp>> || std::is_same_v<_T, arma::subview_col<_Tp>>) ? arma::conv_to<arma::Col<_Tp>>::from(_toSaver) : _toSaver;
    return algebra_io::save(_path, _file, _toSave, _db, _app);
}

/**
* @brief Loads a matrix from a binary, text or HDF5 file chosen by the extension of the file name.
* @tparam _T Matrix type, satisfies HasMatrixType.
* @param _path Path to the directory of the file.
* @param _file Name of the file (".h5", ".bin", ".txt" or ".dat").
* @param _toSet Matrix to fill.
* @param _db Name of the dataset in the HDF5 file (default is "weights").
* @return True if the extension is known, false otherwise.
*/
template <HasMatrixType _T>
inline bool loadAlgebraic(const std::string& _path, const std::string& _file, _T& _toSet, const std::string& _db = "weights")
{
    return algebra_io::load(_path, _file, _toSet, _db);
}

/**
* @brief Loads a vector from a binary, text or HDF5 file chosen by the extension of the file name.
* @tparam _T Vector type, satisfies HasArmaVectorType.
* @param _path Path to the directory of the file.
* @param _file Name of the file (".h5", ".bin", ".txt" or ".dat").
* @param _toSet Vector to fill.
* @param _db Name of the dataset in the HDF5 file (default is "weights").
* @return True if the extension is known, false otherwise.
*/
template<typename _T>
    requires HasArmaVectorType<_T>
inline bool loadAlgebraic(const std::string& _path, const std::string& _file, _T& _toSet, const std::string& _db = "weights")
{
    return algebra_io::load(_path, _file, _toSet, _db);
}

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
