/******************************************************************************
 *
 *  @file src/algebra/udt.h
 *  @brief UDT matrix decompositions (U D T with column-major Armadillo matrices).
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

    // ############################################################# MATRIX DECOMPOSITIONS #############################################################

    // #################################################################################################################################################

    template<typename _T>
    class UDT
    {
    public:
        arma::Mat<_T> U;
        arma::Col<_T> D;            // here we will put D vector - diagonal part of R
        arma::Col<_T> Di;           // here we will put D vector inverse
        arma::Mat<_T> T;
        arma::Col<_T> Db;           // Dmax - for spectral values scaling
        arma::Col<_T> Ds;           // Dmin - for spectral values scaling
    public:
        virtual ~UDT()
        {
            //LOGINFO("Deleting base UDT class", LOG_TYPES::INFO, 2);
        }
        UDT()
        {
            //LOGINFO("Building base UDT class", LOG_TYPES::INFO, 2);
        }
        UDT(const arma::Mat<_T>& M) : UDT<_T>()
        {
            this->U.zeros(M.n_rows, M.n_cols);
            this->T.zeros(M.n_rows, M.n_cols);
            this->D     = arma::zeros(M.n_rows);
            this->Di    = arma::zeros(M.n_rows);
        }
        UDT(const UDT<_T>& o) : U(o.U), D(o.D), Di(o.Di), Db(o.Db), Ds(o.Ds), T(o.T)
        {
            //LOGINFO("Building base UDT class", LOG_TYPES::INFO, 2);
        };
        UDT(UDT<_T>&& o) : U(std::move(o.U)), D(std::move(o.D)), Di(std::move(o.Di)), Db(std::move(o.Db)), Ds(std::move(o.Ds)), T(std::move(o.T))
        {
        };
        UDT(const arma::Mat<_T>& u, const arma::Col<_T>& d, const arma::Mat<_T>& t) : U(u), D(d), Di(1.0/d), Db(d), Ds(d), T(t)
        {
        };
        UDT(arma::Mat<_T>&& u, arma::Col<_T>&& d, arma::Mat<_T>&& t) : U(u), D(d), Di(1.0/d), Ds(d), Db(d), T(t)
        {
        };

        virtual void decompose()                                    = 0;
        virtual void decompose(const arma::Mat<_T>& M)              = 0;
        virtual arma::Mat<_T> eval()
        {
            return U * arma::diagmat(D) * T;
        };

        // spectral decomposition using method by Loh et. al.
        virtual void loh()                                          = 0;
        virtual void loh_inv()                                      = 0;
        virtual void loh_inplace()                                  = 0;

        /*
        * @brief copy assignment
        */
        UDT<_T>& operator=(const UDT<_T>& o)
        {
            U   = o.U;
            D   = o.D;
            Di  = o.Di;
            Ds  = o.Ds;
            Db  = o.Db;
            T   = o.T;
            return *this;
        };

        /*
        * @brief move assignment
        */
        UDT<_T>& operator=(UDT<_T>&& o)
        {
            U   = std::move(o.U);
            D   = std::move(o.D);
            Di  = std::move(o.Di);
            Ds  = std::move(o.Ds);
            Db  = std::move(o.Db);
            T   = std::move(o.T);
            return *this;
        };

        // ###############################################################################################################
        // ############################################## MATRIX OPERATIONS ##############################################
        // ###############################################################################################################

        // ----------------------------------- INVERSE -----------------------------------

        /*
        * @brief Calculates the inverse of the UDT decomposition of a matrix. With return.
        * @returns the inverse of a matrix set by current UDT decomposition
        */
        arma::Mat<_T> inv()
        {
            return arma::solve(T, Di) * U.t();
        };

        /*
        * @brief Calculates the inverse of the UDT decomposition of a matrix.
        * @param M matrix to set the inverse onto.
        */
        void inv(arma::Mat<_T>& M)
        {
            M = arma::solve(T, Di) * U.t();
        };

        // ------------------------------- MULTIPLICATION --------------------------------

        /*
        * @brief Stabilized multiplication of two `UDT` decompositions.
        * @return UDT factorization object
        */
        //static UDT<_T> factMult(const UDT<_T>& A, const UDT<_T>& B){
        //  UDT<_T> ret = A;
        //  ret.factMult(B);
        //  return ret;
        //}

        // -------------------------------------------------------------------------------

        /*
        * @brief Stabilized multiplication of two `UDT` decompositions.
        * @param B second UDT decomposition
        */
        void factMult(const UDT<_T>& B)
        {
            arma::Mat<_T> mat   = T * B.U;      // Tl * Ur
            mat                 = D * mat;      // Rl * (*up)
            mat                 = mat * B.D;
            decompose(mat);
        }

        virtual void factMult(const arma::Mat<_T>& Ml)              = 0;

        // -------------------------------------------------------------------------------

        // --------------------------------- (1+A)^(-1) ----------------------------------
        virtual arma::Mat<_T> inv1P()                               = 0;
        virtual void inv1P(arma::Mat<_T>& setMat)                   = 0;

        // --------------------------------- (A+B)^(-1) ----------------------------------
        virtual arma::Mat<_T> invSum(UDT<_T>* right)                = 0;
        virtual void invSum(UDT<_T>* right, arma::Mat<_T>& setMat)  = 0;
    };

    // %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

    /*
    * @brief UDT decomposition using the QR decomposition
    * @cite doi:10.1016/j.laa.2010.06.023
    */
    template<typename _T>
    class UDT_QR : public UDT<_T>
    {
    protected:
        // arma::Mat<_T> U = Q;     // in this case the U matrix serves as Q
        arma::Mat<_T> R;            // right triangular matrix
        arma::umat P;               // permutation matrix
    public:
        ~UDT_QR()
        {
            //LOGINFO("Deleting UDT QR class", LOG_TYPES::INFO, 2);
        }
        UDT_QR()
        {
            //LOGINFO("Building QR UDT class", LOG_TYPES::INFO, 2);
        }
        UDT_QR(const arma::Mat<_T>& M)
            : UDT<_T>(M)
        {
            //LOGINFO("Building QR UDT class", LOG_TYPES::INFO, 3);
            this->R.zeros(M.n_rows, M.n_cols);
            this->P.zeros(M.n_rows, M.n_cols);
            this->Db    = arma::zeros(M.col(0).n_rows);
            this->Ds    = arma::zeros(M.col(0).n_rows);
        };
        UDT_QR(const arma::Mat<_T>& q, const arma::Mat<_T>& r, const arma::umat& p)
            : R(r), P(p), UDT<_T>(q, arma::ones(q.n_rows), arma::zeros(q.n_rows, q.n_rows))
        {
            decompose();
            this->Db    = arma::zeros(q.col(0).n_rows);
            this->Ds    = arma::zeros(q.col(0).n_rows);
        };
        UDT_QR(const UDT_QR<_T>& o)
            : R(o.R), P(o.P), UDT<_T>(o)
            {
            };
        UDT_QR(UDT_QR<_T>&& o) noexcept
            : R(std::move(o.R)), P(std::move(o.P)), UDT<_T>(std::move(o))
            {
            };

        /*
        * @brief copy assignment operator
        */
        UDT_QR<_T>& operator=(const UDT_QR<_T>& o)
        {
            UDT<_T>::operator=(o);
            R           = o.R;
            P           = o.P;
            this->Db    = o.Db;
            this->Ds    = o.Ds;
            return *this;
        }

        /*
        * @brief move assignment operator
        */
        UDT_QR<_T>& operator=(UDT_QR<_T>&& o)
        {
            UDT<_T>::operator=(std::move(o));
            R           = std::move(o.R);
            P           = std::move(o.P);
            this->Db    = std::move(o.Db);
            this->Ds    = std::move(o.Ds);
            return *this;
        }

        // ###############################################################################################################
        // ############################################# MATRIX DECOMPOSING ##############################################
        // ###############################################################################################################

        /*
        * @brief Create a decomposition using preset matrices
        */
        void decompose() override
        {
            // inverse the vector D during setting
            this->D     =   R.diag();
            this->Di    =   1.0 / this->D;
            this->T     =   ((arma::diagmat(this->Di)) * this->R) * this->P.t();
        }

        /*
        * @brief Create a decomposition
        * @param M Matrix to decompose
        */
        void decompose(const arma::Mat<_T>& M) override
        {
            if(!arma::qr(this->U, this->R, this->P, M))
            {
                throw "Decomposition failed\n";
            }
            decompose();
        }

        // ###############################################################################################################
        // ############################################# MATRIX STABILIZING ##############################################
        // ###############################################################################################################

        /*
        * @brief Loh's decomposition to two scales in UDT QR decomposition. One is lower than 0 and second higher.
        */
        void loh() override
        {
            for (auto i = 0; i < this->R.n_rows; i++)
            {
                if (abs(this->R(i, i)) > 1.0)
                {
                    this->Db(i) = this->R(i, i);    // max (R(i,i), 1)
                    this->Ds(i) = 1.0;              // min (R(i,i), 1)
                }
                else
                {
                    this->Db(i) = 1.0;
                    this->Ds(i) = this->R(i, i);
                }
            }
        }

        /*
        * @brief Loh's decomposition to two scales in UDT QR decomposition. One is lower than 0 and second higher.
        * @warning Saves the inverse to Db = max[R(i,i),1]!
        */
        void loh_inv() override
        {
            for (auto i = 0; i < R.n_rows; i++)
            {
                if (abs(this->D(i)) > 1.0)
                {
                    this->Db(i) = this->Di(i);      // max (R(i,i), 1) - but save the inverse
                    this->Ds(i) = 1.0;              // min (R(i,i), 1)
                }
                else
                {
                    this->Db(i) = 1.0;              //
                    this->Ds(i) = this->D(i);
                }
            }
        }

        /*
        * @brief Loh's decomposition to two scales in UDT QR decomposition. One is lower than 0 and second higher.
        * @attention ->(1, R) -> we save that in R -> therefore change is only made to set R(i,i) to 1
        * @attention ->max(1, R) -> we set that as an inverse onto D already
        * @warning Changes D and R!
        */
        void loh_inplace() override
        {
            for (int i = 0; i < R.n_rows; i++)
            {
                if(abs(R(i, i)) > 1)
                {
                    R(i, i) = 1;                // min(1,R(i,i))
                }
                else
                {                               // (abs(R(i, i)) <= 1)
                    this->Di(i) = 1;            // inv of max(1,R(i,i)) because Di is already an inverse
                }
            }
        }

        // ###############################################################################################################
        // ############################################ MATRIX MULTIPLICATION ############################################
        // ###############################################################################################################

        /*
        * @brief Multiply the UDT decomposition by a matrix from the left
        * @param Ml left matrix
        * Re-factorizes Ml*U*D and composes the resulting triangular factor with T.
        */
        void factMult(const arma::Mat<_T>& Ml) override
        {
            if(!arma::qr(this->U, this->R, this->P, (Ml * this->U) * arma::diagmat(this->R)))
            {
                throw "decomposition failed\n";
            }
            // inverse during setting
            this->D     =   R.diag();
            this->Di    =   1.0 / this->D;
            // premultiply old T by new T from left
            this->T     =   ((arma::diagmat(this->Di) * this->R) * this->P.t()) * this->T;
        }

        /*
        * @brief (UDT + 1)^(-1) with QR decomposition.
        */
        arma::Mat<_T> inv1P() override
        {
            // decompose first
            loh_inv();
            return arma::solve(arma::diagmat(this->Db) * this->U.st() + arma::diagmat(this->Ds) * this->T, arma::diagmat(this->Db) * this->U.st());
        }

        void inv1P(arma::Mat<_T>& setMat) override
        {
            setMat = inv1P();
        };

        // ################################################## (A+B)^(-1) #################################################

        /*
        * @brief Stabilized calculation of [UaDaTa + UbDbTb]^{-1}
        */
        arma::Mat<_T> invSum(UDT<_T>* right) override
        {
            // calculate loh decomposition
            loh();
            right->loh();

            // dimension
            const auto d = this->Ds.n_elem;

            // matL = D_min_a * Ta * Tb^{-1} / D_max_b
            arma::Mat<_T> matL = this->T * arma::inv(arma::trimatu(right->T));
            for(int i = 0; i < d; i++)
            {
                for(int j = 0; j < d; j++)
                {
                    matL(i,j) *= this->Ds(i) / right->Db(j);
                }
            }

            // matR = 1/(D_max_a) * Ua^\\dag * Ub * D_min_b
            arma::Mat<_T> matR = this->U.t() * right->U;
            for(int i = 0; i < d; i++)
            {
                for(int j = 0; j < d; j++)
                {
                    matL(i,j) *= right->Ds(i) / this->Db(j);
                }
            }

            // add two matrices
            matL += matR;

            // create inner decomposition arma::solve(T, Di)
            UDT_QR<_T> inner(matL);
            matR = arma::diagmat(inner.D) * inner.T;
            matR = arma::solve(matR, this->U.t());
            for(int i = 0; i < d; i++)
            {
                for(int j = 0; j < d; j++)
                {
                    matR(i,j) /= right->Db(i) * this->Db(j);
                }
            }

            // decompose again
            inner.decompose(matR);
            inner.U = arma::solve(arma::trimatu(right->T), inner.U);
            inner.T = inner.T * this->U.t();

            // return evaluated one
            return inner.eval();
        }
        void invSum(UDT<_T>* right, arma::Mat<_T>& setMat) override
        {
            setMat = invSum(right);
        }

    };
};

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
