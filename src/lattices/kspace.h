/******************************************************************************
 *
 *  @file src/lattices/kspace.h
 *  @brief Wave-vector grids, high-symmetry points and Brillouin-zone paths.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @details Wave vectors are k = f1 b1 + f2 b2 + f3 b3, with the reciprocal
 *  vectors b_i of Lattice::reciprocal_vectors (a_i . b_j = 2 pi delta_ij) and
 *  the fractional coordinates f_i. All wave vectors are Cartesian, in units of
 *  1 / a.
 *
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

#include "lattices.h"

#include <array>
#include <string>
#include <utility>
#include <vector>

namespace lattices::kspace
{
    /**
     * @brief A named point of the Brillouin zone in fractional coordinates.
     * @details The names are Gamma, X, Y, M, R, K and Kp (the point K').
     */
    struct HighSymmetryPoint
    {
        std::string             label;
        std::array<double, 3>   frac;
        std::string             latex_label;
        std::string             description;
    };

    /**
     * @brief Wave vectors along a path through the Brillouin zone.
     * @details k and frac have one row per path point. dist is the cumulative
     * Cartesian length along the path. labels holds the path index of every
     * high-symmetry point with its plot label. The final point of the last
     * segment has index k.n_rows and is not part of k.
     */
    struct BzPath
    {
        arma::mat                                           k;
        arma::mat                                           frac;
        arma::vec                                           dist;
        std::vector<std::pair<std::size_t, std::string>>    labels;
    };

    /**
     * @brief High-symmetry points of a lattice.
     * @details Follows the class HighSymmetryPoints of the Python package
     * general_lattice. Square: chain (Gamma, X at 1/2, Gamma2 at 1), square (Gamma, X,
     * M, Y) and cubic (Gamma, X, M, R). Triangular and honeycomb: Gamma, M at
     * (1/2, 0), and the zone corners K = (2/3, 1/3) and Kp = (1/3, 2/3) in the
     * basis b1, b2 of reciprocal_vectors, where b1 and b2 enclose 120 degrees. The
     * triangular K of general_lattice, (1/3, 1/3), is not a zone corner for this
     * basis, so it is not used here.
     * @throws std::invalid_argument for a lattice type without a table (hexagonal).
     */
    [[nodiscard]] std::vector<HighSymmetryPoint> high_symmetry_points(const Lattice& lat);

    /**
     * @brief Default path through the high-symmetry points of a lattice.
     * @details Chain: Gamma, X, Gamma2. Square: Gamma, X, M, Gamma. Cubic: Gamma, X,
     * M, Gamma, R, X. Triangular: Gamma, M, K, Gamma. Honeycomb: Gamma, K, M, Gamma.
     */
    [[nodiscard]] std::vector<HighSymmetryPoint> default_bz_path(const Lattice& lat);

    /**
     * @brief Path through the named points, in the given order.
     * @details Names are matched without regard to case. G and \\Gamma stand for
     * Gamma, and a trailing apostrophe stands for the suffix p (K' for Kp).
     * @throws std::invalid_argument for an unknown name.
     */
    [[nodiscard]] std::vector<HighSymmetryPoint> bz_path_from_labels(const Lattice& lat, const std::vector<std::string>& labels);

    /**
     * @brief Straight Cartesian segments between consecutive path points.
     * @details Each segment has points_per_segment points and excludes its end
     * point, so the path has points_per_segment * (path.size() - 1) points. Follows
     * the method brillouin_zone_path of the Python package general_lattice.
     * @param path At least two points.
     * @param points_per_segment At least 1.
     */
    [[nodiscard]] BzPath brillouin_zone_path(const Lattice& lat, const std::vector<HighSymmetryPoint>& path, std::size_t points_per_segment = 40);

    /**
     * @brief Full grid of wave vectors, in the order of the method k_grid of general_lattice.
     * @details Fractional coordinates f_i = n_i / N_i + flux_i / (2 pi N_i) with
     * n_i = 0 .. N_i - 1, so the grid is unshifted (it starts at Gamma, no
     * centering on the zone) and a boundary flux flux_i in radians moves it by
     * flux_i / (2 pi N_i). The row index is (n_x N_y + n_y) N_z + n_z, so z is the
     * fastest axis. This differs from Lattice::get_kVec, which starts at -pi and has x
     * as the fastest axis. Use N_i = 1 for the axes the lattice does not have.
     * @param n Number of points per axis, each at least 1.
     * @param flux Boundary flux per axis, radians.
     * @returns Matrix with one Cartesian wave vector per row, N_x N_y N_z rows.
     */
    [[nodiscard]] arma::mat k_grid(const Lattice& lat, const std::array<std::size_t, 3>& n, const std::array<double, 3>& flux = { 0.0, 0.0, 0.0 });
}

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
