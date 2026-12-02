// Checks the iterative solvers CG, MINRES and MINRES-QLP on small dense real symmetric systems:
// a positive definite one (CG, MINRES, MINRES-QLP) and an indefinite, nonsingular one (MINRES, MINRES-QLP).
// Reference: the direct solution arma::solve(A, b). Each solution must have a relative residual
// ||A x - b|| / ||b|| and a relative distance to the direct solution below 1e-10.

#include "algebra/lin_alg.h"

#include <iostream>
#include <string>

namespace
{
    constexpr double TOLERANCE = 1e-10;

    // symmetric matrix Q diag(d) Q^T with a random orthogonal Q
    arma::mat make_symmetric(const arma::vec& d)
    {
        arma::mat Q, R;
        arma::qr(Q, R, arma::randn<arma::mat>(d.n_elem, d.n_elem));
        return Q * arma::diagmat(d) * Q.t();
    }

    bool check(const std::string& name, const arma::vec& x, const arma::mat& A, const arma::vec& b, const arma::vec& x_direct)
    {
        const double residual   = arma::norm(A * x - b) / arma::norm(b);
        const double distance   = arma::norm(x - x_direct) / arma::norm(x_direct);
        const bool ok           = residual < TOLERANCE && distance < TOLERANCE;
        std::cout << name << ": residual " << residual << ", distance to direct " << distance << (ok ? " ok" : " FAILED") << std::endl;
        return ok;
    }

    bool run(const std::string& label, const arma::mat& A, const arma::vec& b, bool with_cg)
    {
        namespace S             = algebra::Solvers::General;
        const arma::vec x_direct = arma::solve(A, b);
        const size_t max_iter   = 10 * A.n_rows;
        const double eps        = 1e-14;
        bool ok                 = true;
        if(with_cg)
            ok &= check(label + " CG", S::CG::conjugate_gradient<double>(A, b, nullptr, eps * eps, max_iter, nullptr, -1.0), A, b, x_direct);
        ok &= check(label + " MINRES", S::MINRES::minres<double>(A, b, nullptr, eps, max_iter, nullptr, -1.0), A, b, x_direct);
        ok &= check(label + " MINRES-QLP", S::MINRES_QLP::minres_qlp<double>(A, b, nullptr, eps, max_iter, nullptr, -1.0), A, b, x_direct);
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
    return ok ? 0 : 1;
}
