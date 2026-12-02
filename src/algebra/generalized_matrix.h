/******************************************************************************
 *
 *  @file src/algebra/generalized_matrix.h
 *  @brief Defines the GeneralizedMatrix class for handling both sparse and dense matrices.
 *
 *  @project general_cpp
 *  @author Maksymilian Kliczkowski
 *  @details This header defines the GeneralizedMatrix class, which provides a unified
 *  interface for working with both sparse and dense matrices using the Armadillo library.
 *  The class supports various matrix operations, including element access, arithmetic operations,
 *  and matrix transformations. It is templated to support different data types.
 *
 *  @copyright  : (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 *  @changelog  :
 *  - 01/06/2024 - [MK] Initial creation
 *  - 15/06/2026 - [MK] Modernizing the class
 ******************************************************************************/

#pragma once

#include "lin_alg.h"
#include <complex>
#include <functional>
#include <stdexcept>

// ############################################################################################################


/**
* @class GeneralizedMatrix
* @brief A class for handling both sparse and dense matrices using Armadillo library.
*
* This class provides a unified interface for working with both sparse and dense matrices.
* It supports various matrix operations, including element access, arithmetic operations,
* and matrix transformations. The class is templated to support different data types.
*
* @tparam _T The type of the matrix elements. Default is double.
*
* @section Example
* @code
*   GeneralizedMatrix<double> mat(5, 5, true);  // Create a 5x5 sparse matrix
*   mat.set(0, 0, 1.0);                             // Set element (0,0) to 1.0
*   mat.print();                                    // Print the matrix
* @endcode
* @author Maksymilian Kliczkowski (WUST, Poland)
*/
template <typename _T = double>
class GeneralizedMatrix
{
public:
    size_t n_rows   = 0;
    size_t n_cols   = 0;

    // sparsity flag
    bool isSparse_  = true;
protected:
    // number of elements
    u64 Nh_         = 1;

    // matrices placeholders
    arma::SpMat<_T> H_sparse_;
    arma::Mat<_T> H_dense_;

    // matrix-free representation: when set, the operator is applied through
    // this callable and no sparse/dense matrix is materialized.
    bool isMatrixFree_ = false;
    std::function<arma::Col<_T>(const arma::Col<_T>&)> matvec_;

public:

    // ##################################

    // Constructors

    // Destructor
    ~GeneralizedMatrix()
    {
        //DESTRUCTOR_CALL;
    }

    // Default constructor
    GeneralizedMatrix() = default;

    // Constructor for distinguishing between sparse and dense matrices
    GeneralizedMatrix(u64 _Nh, bool _isSparse = true)
        : n_rows(_Nh), n_cols(_Nh), isSparse_(_isSparse), Nh_(_Nh)
    {
        if(isSparse_)
        {
            H_sparse_ = arma::SpMat<_T>(Nh_, Nh_);
        }
        else
        {
            H_dense_ = arma::Mat<_T>(Nh_, Nh_, arma::fill::zeros);
        }
    }

    // Constructor for distinguishing between sparse and dense matrices - with different number of rows and columns
    GeneralizedMatrix(u64 _nrows, u64 _ncols, bool _isSparse = true)
        : n_rows(_nrows), n_cols(_ncols), isSparse_(_isSparse), Nh_(_nrows)
    {
        if(isSparse_)
        {
            H_sparse_ = arma::SpMat<_T>(_nrows, _ncols);
        }
        else
        {
            H_dense_ = arma::Mat<_T>(_nrows, _ncols, arma::fill::zeros);
        }
    }

    // Constructor for dense matrices
    GeneralizedMatrix(const arma::Mat<_T>& _H)
        : isSparse_(false), Nh_(_H.n_rows), H_dense_(_H)
    {
        this->n_cols    = _H.n_cols;
        this->n_rows    = _H.n_rows;
        CONSTRUCTOR_CALL;
    }

    // Constructor for sparse matrices
    GeneralizedMatrix(const arma::SpMat<_T>& _H)
        : isSparse_(true), Nh_(_H.n_rows), H_sparse_(_H)
    {
        this->n_cols    = _H.n_cols;
        this->n_rows    = _H.n_rows;
        CONSTRUCTOR_CALL;
    }

    // Matrix-free constructor: the operator of dimension _Nh is defined only
    // through its action _matvec(x) = A x; no matrix is ever stored. Use this
    // to feed iterative solvers / Lanczos without spawning the matrix.
    GeneralizedMatrix(u64 _Nh, std::function<arma::Col<_T>(const arma::Col<_T>&)> _matvec)
        : n_rows(_Nh), n_cols(_Nh), isSparse_(false), Nh_(_Nh),
          isMatrixFree_(true), matvec_(std::move(_matvec))
    {
        CONSTRUCTOR_CALL;
    }

    // copy constructor
    GeneralizedMatrix(const GeneralizedMatrix& _H)
    {
        this->isSparse_ = _H.isSparse_;
        this->Nh_       = _H.Nh_;
        this->n_cols    = _H.n_cols;
        this->n_rows    = _H.n_rows;

        // copy the matrix
        if (this->isSparse_)
        {
            this->H_dense_.clear();
            this->H_sparse_ = _H.H_sparse_;
        }
        else
        {
            this->H_sparse_.clear();
            this->H_dense_  = _H.H_dense_;
        }
    }

    // move constructor
    GeneralizedMatrix(GeneralizedMatrix&& _H) noexcept
    {
        this->isSparse_ = _H.isSparse_;
        this->Nh_       = _H.Nh_;
        this->n_cols    = _H.n_cols;
        this->n_rows    = _H.n_rows;

        // move the matrix
        if (this->isSparse_)
        {
            this->H_dense_.clear();
            this->H_sparse_ = std::move(_H.H_sparse_);
        }
        else
        {
            this->H_sparse_.clear();
            this->H_dense_ = std::move(_H.H_dense_);
        }
    }

    // ##################################

    // Access operator
    _T operator()(u64 row, u64 col)
    {
        if(this->isSparse_)
        {
            return this->H_sparse_(row, col);
        }
        return this->H_dense_(row, col);
    }

    _T operator()(u64 row, u64 col) const
    {
        if(this->isSparse_)
        {
            return this->H_sparse_(row, col);
        }
        return this->H_dense_(row, col);
    }

    //const _T& operator()(u64 row, u64 col) const
    //{
    //  if (this->isSparse_)
    //      return this->H_sparse_(row, col);
    //  return this->H_dense_(row, col);
    //}

    _T get(size_t _row, size_t _col) const
    {
        if(this->isSparse_)
        {
            return this->H_sparse_(_row, _col);
        }
        return this->H_dense_(_row, _col);
    }

    // ##################################

    // Getters
    auto t()                const -> GeneralizedMatrix<_T>
    {
        return this->isSparse_ ? GeneralizedMatrix<_T>(this->H_sparse_.t()) : GeneralizedMatrix<_T>(this->H_dense_.t());
    }
    auto st()               const -> GeneralizedMatrix<_T>
    {
        return this->isSparse_ ? GeneralizedMatrix<_T>(this->H_sparse_.st()) : GeneralizedMatrix<_T>(this->H_dense_.st());
    }
    auto getEnergyWidth()   const -> _T
    {
        return this->isSparse_ ? arma::trace(this->H_sparse_ * this->H_sparse_) : arma::trace(this->H_dense_ * this->H_dense_);
    }
    auto meanLevelSpacing() const -> double;
    // diagonal
    auto diag()             const -> arma::Col<_T>;
    auto diag(size_t _k)    const -> arma::Col<_T>;
    auto diagD()            -> arma::diagview<_T>
    {
        return this->H_dense_.diag();
    }
    auto diagD(size_t k)    -> arma::diagview<_T>
    {
        return this->H_dense_.diag(k);
    }
    auto diagSp()           -> arma::spdiagview<_T>
    {
        return this->H_sparse_.diag();
    }
    auto diagSp(size_t k)   -> arma::spdiagview<_T>
    {
        return this->H_sparse_.diag(k);
    }
    auto getNh()            const -> u64
    {
        return this->Nh_;
    }
    auto isSparse()         const -> bool
    {
        return this->isSparse_;
    }
    auto isMatrixFree()     const -> bool
    {
        return this->isMatrixFree_;
    }

    // In-place y = A x — reuses the caller's buffer; no allocation when y is pre-sized.
    // Solvers and Lanczos loops should use this overload to avoid per-iteration allocation.
    void apply(const arma::Col<_T>& _x, arma::Col<_T>& _y) const
    {
        if (this->isMatrixFree_)
        {
            if(!this->matvec_)
            {
                throw std::runtime_error("GeneralizedMatrix: matrix-free operator has no callable.");
            }
            _y = this->matvec_(_x);
            return;
        }
        if(this->isSparse_)
        {
            _y = this->H_sparse_ * _x;
        }
        else
        {
            _y = this->H_dense_ * _x;
        }
    }
    // Returning form — backward-compatible; implemented via in-place overload.
    [[nodiscard]] auto apply(const arma::Col<_T>& _x) const -> arma::Col<_T>
    {
        arma::Col<_T> _y(_x.n_elem);
        this->apply(_x, _y);
        return _y;
    }
    // operator* on a column is the natural spelling of apply.
    [[nodiscard]] auto operator*(const arma::Col<_T>& _x) const -> arma::Col<_T>    { return this->apply(_x); }
    auto getSparse()        -> arma::SpMat<_T>&
    {
        return this->H_sparse_;
    }
    auto getSparse()        const -> const arma::SpMat<_T>&
    {
        return this->H_sparse_;
    }
    auto getDense()         -> arma::Mat<_T>&
    {
        return this->H_dense_;
    }
    auto getDense()         const -> const arma::Mat<_T>&
    {
        return this->H_dense_;
    }
    auto size()             const -> u64
    {
        return this->Nh_;
    }
    // Method to convert to dense matrix
    auto toDense()          const -> arma::Mat<_T>
    {
        return arma::Mat<_T>(H_sparse_);
    }

    // Method to convert to sparse matrix
    auto toSparse()         const -> arma::SpMat<_T>
    {
        return arma::SpMat<_T>(H_dense_);
    }
    auto symmetrize()       -> void;
    auto standarize()       -> void;

    // Setters
    void setSparse(const arma::SpMat<_T>& _H)
    {
        this->isSparse_ = true;
        this->H_dense_.clear();
        this->H_sparse_ = _H;
    }
    void setDense(const arma::Mat<_T>& _H)
    {
        this->isSparse_ = false;
        this->H_sparse_.clear();
        this->H_dense_ = _H;
    }

    // ##################################

    template<typename _T2>
    void set(u64 _row, u64 _col, _T2 _val)
    {
        if(this->isSparse_)
        {
            this->H_sparse_(_row, _col) = _val;
        }
        else
        {
            this->H_dense_(_row, _col) = _val;
        }
    }
    template<typename _T2>
    void add(u64 _row, u64 _col, _T2 _val)
    {
        if(this->isSparse_)
        {
            this->H_sparse_(_row, _col) += _val;
        }
        else
        {
            this->H_dense_(_row, _col) += _val;
        }
    }
    template<typename _T2>
    void sub(u64 _row, u64 _col, _T2 _val)
    {
        if(this->isSparse_)
        {
            this->H_sparse_(_row, _col) -= _val;
        }
        else
        {
            this->H_dense_(_row, _col) -= _val;
        }
    }
    template<typename _T2>
    void mul(u64 _row, u64 _col, _T2 _val)
    {
        if(this->isSparse_)
        {
            this->H_sparse_(_row, _col) *= _val;
        }
        else
        {
            this->H_dense_(_row, _col) *= _val;
        }
    }
    template<typename _T2>
    void div(u64 _row, u64 _col, _T2 _val)
    {
        if(this->isSparse_)
        {
            this->H_sparse_(_row, _col) /= _val;
        }
        else
        {
            this->H_dense_(_row, _col) /= _val;
        }
    }

    // ##################################

    // Overloaded operators

    // Copy assignment operator

    template<typename _T2>
    GeneralizedMatrix<_T>& operator=(const GeneralizedMatrix<_T2>& other)
    {
        // Check for self-assignment
        if (this != &other)
        {
            this->isSparse_ = other.isSparse_;
            this->Nh_ = other.Nh_;
            if (isSparse_)
            {
                this->H_dense_.clear();
                this->H_sparse_ = algebra::cast<_T>(other.H_sparse_);
            }
            else
            {
                this->H_sparse_.clear();
                this->H_dense_ = algebra::cast<_T>(other.H_dense_);
            }
        }
        return *this;
    }

    GeneralizedMatrix<_T>& operator=(const GeneralizedMatrix<_T>& other)
    {
        // Check for self-assignment
        if (this != &other)
        {
            this->isSparse_     = other.isSparse_;
            this->Nh_           = other.Nh_;
            if (isSparse_)
            {
                this->H_dense_.clear();
                this->H_sparse_ = other.H_sparse_;
            }
            else
            {
                this->H_sparse_.clear();
                this->H_dense_  = other.H_dense_;
            }
        }
        return *this;
    }

    // Move assignment operator

    template<typename _T2>
    GeneralizedMatrix<_T>& operator=(GeneralizedMatrix<_T2>&& other) noexcept
    {
        // Check for self-assignment
        if (this != &other)
        {
            this->isSparse_ = other.isSparse_;
            this->Nh_ = other.Nh_;
            if (isSparse_)
            {
                this->H_dense_.clear();
                this->H_sparse_ = std::move(other.H_sparse_);
            }
            else
            {
                this->H_sparse_.clear();
                this->H_dense_ = std::move(other.H_dense_);
            }
        }
        return *this;
    }

    GeneralizedMatrix<_T>& operator=(GeneralizedMatrix<_T>&& other) noexcept
    {
        // Check for self-assignment
        if (this != &other)
        {
            this->isSparse_     = other.isSparse_;
            this->Nh_           = other.Nh_;
            this->n_cols        = other.n_cols;
            this->n_rows        = other.n_rows;
            if (isSparse_)
            {
                this->H_dense_.clear();
                this->H_sparse_ = std::move(other.H_sparse_);
            }
            else
            {
                this->H_sparse_.clear();
                this->H_dense_  = std::move(other.H_dense_);
            }
        }
        return *this;
    }

    // Assignment operator for dense matrices
    GeneralizedMatrix<_T>& operator=(const arma::Mat<_T>& _H)
    {
        this->isSparse_     = false;
        this->H_sparse_.clear();
        this->H_dense_      = _H;
        this->n_cols        = _H.n_cols;
        this->n_rows        = _H.n_rows;
        return *this;
    }

    // Assignment operator for sparse matrices
    GeneralizedMatrix<_T>& operator=(const arma::SpMat<_T>& _H)
    {
        this->isSparse_ = true;
        this->H_dense_.clear();
        this->H_sparse_ = _H;
        this->n_cols    = _H.n_cols;
        this->n_rows    = _H.n_rows;
        return *this;
    }

    // Move assignment operator for dense matrices
    GeneralizedMatrix<_T>& operator=(const arma::Mat<_T>&& _H)
    {
        this->isSparse_ = false;
        this->H_sparse_.clear();
        this->H_dense_  = std::move(_H);
        this->n_cols    = _H.n_cols;
        this->n_rows    = _H.n_rows;
        return *this;
    }

    // Move assignment operator for sparse matrices
    GeneralizedMatrix<_T>& operator=(const arma::SpMat<_T>&& _H)
    {
        this->isSparse_ = true;
        this->H_dense_.clear();
        this->H_sparse_ = std::move(_H);
        this->n_cols    = _H.n_cols;
        this->n_rows    = _H.n_rows;
        return *this;
    }
    // ##################################

    // ---- MULTIPLICATION OPERATORS ----

    // ##################################

    template<typename _T2>
    typename std::enable_if<std::is_arithmetic<_T2>::value, GeneralizedMatrix<_T>>::type
        operator*(_T2 _val) const
    {
        GeneralizedMatrix<_T> _result = *this;
        if(this->isSparse_)
        {
            _result.H_sparse_ *= _val;
        }
        else
        {
            _result.H_dense_ *= _val;
        }
        return _result;
    }

    // vectors and columns
    template<typename _OtherType> const
    typename std::enable_if<
            std::is_same_v<_OtherType, arma::Col<typename _OtherType::elem_type>>           ||
            std::is_same_v<_OtherType, arma::subview_col<typename _OtherType::elem_type>>   ||
            std::is_same_v<_OtherType, arma::subview<typename _OtherType::elem_type>>,
    arma::Col<typename std::common_type<_T, typename _OtherType::elem_type>::type>>::type
        operator*(const _OtherType& other) const
    {
        using ResultType = typename std::common_type<_T, typename _OtherType::elem_type>::type;
        if(this->isSparse_)
        {
            return arma::Col<ResultType>(this->H_sparse_ * other);
        }
        return arma::Col<ResultType>(algebra::cast<ResultType>(this->H_dense_) * other);
    }

    template<typename _OtherType>
    typename std::enable_if<
            std::is_same_v<_OtherType, arma::Mat<typename _OtherType::elem_type>> ||
            std::is_same_v<_OtherType, arma::SpMat<typename _OtherType::elem_type>>,
    GeneralizedMatrix<typename std::common_type<_T, typename _OtherType::elem_type>::type>>::type
        operator*(const _OtherType& other) const
    {
        using ResultType    = typename std::common_type<_T, typename _OtherType::elem_type>::type;
        GeneralizedMatrix<ResultType> _result(this->Nh_, this->isSparse_);

        // check the same type of matrix - matrix multiplication shall return GeneralMatrix type
        if constexpr (std::is_same_v<_OtherType, arma::Mat<_T>> || std::is_same_v<_OtherType, arma::SpMat<_T>>)
        {
            if(other.n_rows != this->Nh_)
            {
                throw std::invalid_argument("Matrix rows must match vector/matrix rows.");
            }
            if(this->isSparse_)
            {
                _result.H_sparse_   = algebra::cast<ResultType>(this->H_sparse_) * algebra::cast<ResultType>(other);
            }
            else
            {
                _result.H_dense_    = algebra::cast<ResultType>(this->H_dense_) * algebra::cast<ResultType>(other);
            }
        }
        else
        {
            static_assert(arma::is_arma_type<_OtherType>::value, "Invalid type for matrix multiplication.");
        }
        return _result;
    }

    // ##################################

    // Override addition operator for dense and sparse matrices
    template<typename _T2>
    GeneralizedMatrix<typename std::common_type<_T, _T2>> operator+(const GeneralizedMatrix<_T2>& other) const
    {
        using _common = typename std::common_type<_T, _T2>;

        GeneralizedMatrix<_common> result(this->Nh_, this->isSparse_);

        if(this->isSparse_ && other.isSparse_)
        {
            result.H_sparse_ = algebra::cast<_common>(this->H_sparse_) + algebra::cast<_common>(other.H_sparse_);
        }
        else if(!this->isSparse_ && !other.isSparse_)
        {
            result.H_dense_ = algebra::cast<_common>(this->H_dense_) + algebra::cast<_common>(other.H_dense_);
        }
        else
        {
            // Convert sparse to dense or dense to sparse for addition
            result.reset();
            result.H_dense_ = arma::Mat<_common>(algebra::cast<_common>(H_sparse_)) + algebra::cast<_common>(other.H_dense_);
        }
        return result;
    }

    template<typename _T2>
    GeneralizedMatrix<_T>& operator+=(const GeneralizedMatrix<_T2>& other)
    {
        if(this->isSparse_ && other.isSparse_)
        {
            this->H_sparse_ += algebra::cast<_T>(other.H_sparse_);
        }
        else if(!this->isSparse_ && !other.isSparse_)
        {
            this->H_dense_ += algebra::cast<_T>(other.H_dense_);
        }
        else
        {
            // Convert sparse to dense or dense to sparse for addition
            this->H_dense_ = arma::Mat<_T>(algebra::cast<_T>(H_sparse_)) + algebra::cast<_T>(other.H_dense_);
            this->isSparse_ = false;
        }
        return *this;
    }

    template<typename _T2>
    friend GeneralizedMatrix<typename std::common_type<_T, _T2>> operator+(const GeneralizedMatrix<_T2>& lhs, const GeneralizedMatrix<_T2>& rhs)
    {
        using _common = typename std::common_type<_T, _T2>;
        GeneralizedMatrix<_common> result(lhs);
        if (lhs.isSparse_ && rhs.isSparse_)
        {
            result.H_sparse_ += algebra::cast<_common>(rhs.getSparse());
        }
        else if(lhs.isSparse_ && !rhs.isSparse_)
        {
            result.H_dense_ = algebra::cast<_common>(lhs.getSparse()) + algebra::cast<_common>(rhs.getDense());
            result.isSparse_ = false;
        }
        else if (!lhs.isSparse_ && rhs.isSparse_)
        {
            result.H_dense_ = algebra::cast<_common>(lhs.getDense()) + algebra::cast<_common>(rhs.getSparse());
            result.isSparse_ = false;
        }
        else
        {
            result.H_dense_ += algebra::cast<_common>(rhs.getDense());
        }

        return result;
    }

    // Addition operator overload to add HamiltonianMatrix with arma::Mat

    GeneralizedMatrix<_T>& operator+=(const arma::Mat<_T>& rhs)
    {
        if(this->isSparse_)
        {
            this->H_sparse_ += algebra::cast<_T>(rhs);
        }
        else
        {
            this->H_dense_ += algebra::cast<_T>(rhs);
        }
        return *this;
    }

    // Addition operator overload to add HamiltonianMatrix with arma::SpMat
    template<typename _T2>
    friend GeneralizedMatrix<typename std::common_type<_T, _T2>> operator+(const GeneralizedMatrix<_T2>& lhs, const arma::SpMat<_T2>& rhs)
    {
        using _common = typename std::common_type<_T, _T2>;
        GeneralizedMatrix<_common> result(lhs);
        if(lhs.isSparse_)
        {
            result.H_sparse_ += algebra::cast<_common>(rhs);
        }
        else
        {
            result.H_dense_ += algebra::cast<_common>(rhs);
        }
        return result;
    }

    GeneralizedMatrix<_T>& operator+=(const arma::SpMat<_T>& rhs)
    {
        if(this->isSparse_)
        {
            this->H_sparse_ += algebra::cast<_T>(rhs);
        }
        else
        {
            this->H_dense_ += algebra::cast<_T>(rhs);
        }
        return *this;
    }

    // ##################################

    void print() const
    {
        if(isSparse_)
        {
            this->H_sparse_.print("Sparse Matrix:");
        }
        else
        {
            this->H_dense_.print("Dense Matrix:");
        }
    }

    void reset()
    {
        this->H_sparse_.clear();
        this->H_dense_.clear();
    }

    // ##################################

    // Override cast operator to convert to arma::Mat<_T>
    operator arma::Mat<_T>() const
    {
        if(this->isSparse_)
        {
            return arma::Mat<_T>(H_sparse_);
        }
        return H_dense_;
    }

    // Override cast operator to convert to arma::SpMat<_T>
    operator arma::SpMat<_T>() const
    {
        if(this->isSparse_)
        {
            return H_sparse_;
        }
        return arma::SpMat<_T>(H_dense_);
    }

    // ##################################

    _T trace() const
    {
        if(this->isSparse_)
        {
            return arma::trace(this->H_sparse_);
        }
        return arma::trace(this->H_dense_);
    }

    _T norm(const char* method = "fro") const
    {
        if(this->isSparse_)
        {
            return arma::norm(this->H_sparse_, method);
        }
        return arma::norm(this->H_dense_, method);
    }

    _T hsnorm() const
    {
        if(this->isSparse_)
        {
            return arma::trace(this->H_sparse_ * this->H_sparse_) / (double)this->n_rows;
        }
        return arma::trace(this->H_dense_ * this->H_dense_) / (double)this->n_rows;

    }

    // Maximum element of the matrix
    _T max() const
    {
        if (this->isSparse_)
        {
            return arma::max(arma::nonzeros(this->H_sparse_));
        }
        return arma::max(arma::vectorise(this->H_dense_));
    }

    // Minimum element of the matrix
    _T min() const
    {
        if (this->isSparse_)
        {
            return arma::min(arma::nonzeros(this->H_sparse_));
        }
        return arma::min(arma::vectorise(this->H_dense_));
    }

    // Mean of the matrix elements
    _T mean() const
    {
        if (this->isSparse_)
        {
            return arma::mean(arma::nonzeros(H_sparse_));
        }
        return arma::mean(arma::vectorise(this->H_dense_));
    }


};

// ############################################################################################################

/*
* @brief Method to get the mean level spacing of the matrix.
*/
template<typename _T>
inline double GeneralizedMatrix<_T>::meanLevelSpacing() const
{
    if (this->isSparse_)
    {
        const auto _Nh      = this->n_rows;
        const auto _trace   = algebra::cast<_T>(arma::trace(this->H_sparse_)) / (double)_Nh;
        const auto _trace2  = algebra::cast<_T>(arma::trace(arma::square(this->H_sparse_))) / (double)_Nh;
        return algebra::cast<double>(_trace2 - _trace * _trace);
    }
    const auto _Nh      = this->n_rows;
    const auto _trace   = algebra::cast<_T>(arma::trace(this->H_dense_)) / (double)_Nh;
    const auto _trace2  = algebra::cast<_T>(arma::trace(arma::square(this->H_dense_))) / (double)_Nh;
    return algebra::cast<double>(_trace2 - _trace * _trace);
}

// ############################################################################################################

/*
* @brief Method to get the diagonal of the matrix.
*/
template<typename _T>
inline arma::Col<_T> GeneralizedMatrix<_T>::diag() const
{
    if(this->isSparse_)
    {
        return static_cast<arma::Col<_T>>(this->H_sparse_.diag());
    }
    return this->H_dense_.diag();
}

// ############################################################################################################

/*
* @brief Method to get the diagonal of the matrix.
* @param _k: The diagonal index.
*/
template<typename _T>
inline arma::Col<_T> GeneralizedMatrix<_T>::diag(size_t _k) const
{
    if(this->isSparse_)
    {
        return static_cast<arma::Col<_T>>(this->H_sparse_.diag(_k));
    }
    return this->H_dense_.diag(_k);
}

// ############################################################################################################

/*
* @brief Method to symmetrize the Hamiltonian matrix.
* A = 0.5*(A + A^T)
* @returns void
*/
template<typename _T>
inline void GeneralizedMatrix<_T>::symmetrize()
{
    if(this->isSparse_)
    {
        this->H_sparse_ = 0.5 * (this->H_sparse_ + this->H_sparse_.t());
    }
    else
    {
        this->H_dense_ = 0.5 * (this->H_dense_ + this->H_dense_.t());
    }
}

// ############################################################################################################

/*
* @brief Method to standarize the Hamiltonian matrix.
* A = A - tr(A)/n_rows
* A = A / sqrt(tr(A^2)/n_rows)
* The operator becomes traceless and normalized - with a Hilbert-Schmidt norm of 1.
* @returns void
*/
template<typename _T>
inline void GeneralizedMatrix<_T>::standarize()
{
    if
    (this->isSparse_)
    {
        auto _trace             = arma::trace(this->H_sparse_) / (double)this->n_rows;
        this->H_sparse_.diag()  -= _trace;
        auto _Hs                = arma::trace(this->H_sparse_ * this->H_sparse_) / (double)this->n_rows;

        // check if the Hilbert-Schmidt norm is zero - then return the trace back!
        if(_Hs == 0.0)
        {
            this->H_sparse_.diag() += _trace;
            _Hs                 = arma::trace(this->H_sparse_ * this->H_sparse_) / (double)this->n_rows;
            #ifdef _DEBUG
                std::cout << "The Hilbert-Schmidt norm is zero. Returning trace back." << std::endl;
            #endif
        }

        // check if the Hilbert-Schmidt norm is zero
        if(_Hs == 0.0)
        {
            throw std::runtime_error("The Hilbert-Schmidt norm is zero.");
        }

        this->H_sparse_         = this->H_sparse_ / std::sqrt(_Hs);
    }
    else
    {
        auto _trace             = arma::trace(this->H_dense_) / (double)this->n_rows;
        this->H_dense_.diag()   -= _trace;
        auto _Hs                = arma::trace(this->H_dense_ * this->H_dense_) / (double)this->n_rows;

        // check if the Hilbert-Schmidt norm is zero - then return the trace back!
        if(_Hs == 0.0)
        {
            this->H_dense_.diag() += _trace;
            _Hs                 = arma::trace(this->H_dense_ * this->H_dense_) / (double)this->n_rows;
            #ifdef _DEBUG
                std::cout << "The Hilbert-Schmidt norm is zero. Returning trace back." << std::endl;
            #endif
        }

        if(_Hs == 0.0)
        {
            throw std::runtime_error("The Hilbert-Schmidt norm is zero.");
        }

        this->H_dense_          = this->H_dense_ / std::sqrt(_Hs);
    }
}

// ############################################################################################################

template<typename _T>
using GeneralizedMatrixFunction = std::function<GeneralizedMatrix<_T>(size_t _Ns)>;

// ############################################################################################################

// for the cast

namespace algebra
{

    template <typename _T>
    inline auto cast(const GeneralizedMatrix<_T>& x) -> GeneralizedMatrix<_T>
    {
        return x;
    };

    template <typename _T>
    inline auto cast(const GeneralizedMatrix<std::complex<double>>& x) -> GeneralizedMatrix<_T>
    {
        GeneralizedMatrix<_T> _result(x.size(), x.isSparse());
        if(x.isSparse())
        {
            _result.setSparse(arma::conv_to<arma::SpMat<_T>>::from(x.getSparse()));
        }
        else
        {
            _result.setDense(arma::conv_to<arma::Mat<_T>>::from(x.getDense()));
        }
        return _result;
    };

    template <>
    inline auto cast(const GeneralizedMatrix<std::complex<double>>& x) -> GeneralizedMatrix<double>
    {
        GeneralizedMatrix<double> _result(x.size(), x.isSparse());
        if(x.isSparse())
        {
            _result.setSparse(arma::conv_to<arma::SpMat<double>>::from(x.getSparse()));
        }
        else
        {
            _result.setDense(arma::conv_to<arma::Mat<double>>::from(x.getDense()));
        }
        return _result;
    };
};

// ------------------------------------------------------------------------------------------------------------------
//! EOF
// ------------------------------------------------------------------------------------------------------------------
