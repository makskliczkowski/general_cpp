/******************************************************************************
 *
 *  @file tests/solvers_test.cpp
 *  @brief Checks the iterative solvers CG, MINRES and MINRES-QLP on small dense systems.
 *
 *  The systems are symmetric (real) and Hermitian (complex): a positive definite one
 *  (CG, MINRES, MINRES-QLP) and an indefinite, nonsingular one (MINRES, MINRES-QLP).
 *  Reference: the direct solution arma::solve(A, b). Each solution must have a relative residual
 *  ||A x - b|| / ||b|| and a relative distance to the direct solution below 1e-10.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#include "algebra/lin_alg.h"

#include <complex>
#include <iostream>
#include <string>

namespace
{
    constexpr double TOLERANCE = 1e-10;

    // symmetric matrix Q diag(d) Q^T with a random orthogonal Q
    arma::mat make_symmetric(const arma::vec& d)
    {
        arma::mat Q;
        arma::mat R;
        arma::qr(Q, R, arma::randn<arma::mat>(d.n_elem, d.n_elem));
        return Q * arma::diagmat(d) * Q.t();
    }

    // Hermitian matrix Q diag(d) Q^H with a random unitary Q
    arma::cx_mat make_hermitian(const arma::vec& d)
    {
        arma::cx_mat Q;
        arma::cx_mat R;
        arma::qr(Q, R, arma::randn<arma::cx_mat>(d.n_elem, d.n_elem));
        return Q * arma::diagmat(arma::conv_to<arma::cx_vec>::from(d)) * Q.t();
    }

    template <typename _T>
    bool check(const std::string& name, const arma::Col<_T>& x, const arma::Mat<_T>& A, const arma::Col<_T>& b, const arma::Col<_T>& x_direct)
    {
        const double residual   = arma::norm(A * x - b) / arma::norm(b);
        const double distance   = arma::norm(x - x_direct) / arma::norm(x_direct);
        const bool ok           = residual < TOLERANCE && distance < TOLERANCE;
        std::cout << name << ": residual " << residual << ", distance to direct " << distance << (ok ? " ok" : " FAILED") << std::endl;
        return ok;
    }

    template <typename _T>
    bool run(const std::string& label, const arma::Mat<_T>& A, const arma::Col<_T>& b, bool with_cg)
    {
        namespace S                 = algebra::Solvers::General;
        const arma::Col<_T> x_direct = arma::solve(A, b);
        const size_t max_iter       = 10 * A.n_rows;
        const double eps            = 1e-14;
        bool ok                     = true;
        if(with_cg)
        {
            ok &= check<_T>(label + " CG", S::CG::conjugate_gradient<_T>(A, b, nullptr, eps * eps, max_iter, nullptr, -1.0), A, b, x_direct);
        }
        ok &= check<_T>(label + " MINRES", S::MINRES::minres<_T>(A, b, nullptr, eps, max_iter, nullptr, -1.0), A, b, x_direct);
        ok &= check<_T>(label + " MINRES-QLP", S::MINRES_QLP::minres_qlp<_T>(A, b, nullptr, eps, max_iter, nullptr, -1.0), A, b, x_direct);
        return ok;
    }
} // namespace

int main()
{
    arma::arma_rng::set_seed(12345);
    const arma::uword n     = 20;
    const arma::vec b       = arma::randn<arma::vec>(n);
    const arma::vec d_pos   = arma::linspace<arma::vec>(1.0, 5.0, n);
    arma::vec d_ind         = d_pos;
    d_ind.head(n / 2)       *= -1.0;

    bool ok = run("SPD", make_symmetric(d_pos), b, true);
    ok &= run("indefinite", make_symmetric(d_ind), b, false);

    const arma::cx_vec b_cx = arma::randn<arma::cx_vec>(n);
    ok &= run("complex Hermitian SPD", make_hermitian(d_pos), b_cx, true);
    ok &= run("complex Hermitian indefinite", make_hermitian(d_ind), b_cx, false);
    return ok ? 0 : 1;
}

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
