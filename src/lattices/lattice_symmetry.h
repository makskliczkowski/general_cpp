/******************************************************************************
 *
 *  @file src/lattices/lattice_symmetry.h
 *  @brief Lattice symmetry group permutations and Cayley tables.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @details Generates point, translation and space groups for various lattices.
 *
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace LatticeSym
{
    //! Site permutation, new_site = perm[old_site].
    using Perm = std::vector<uint32_t>;

    /**
     * @brief Translation by one unit cell along one axis, with the boundary phase.
     * @details The operator acts as T|i> = phase[i] |perm[i]>. The phase is
     * exp(-i flux) on the sites whose cell sits on the last layer along the axis,
     * and 1 elsewhere. With boundary-gauge hopping and flux phi, T^L = exp(-i phi)
     * on every site, where L is the number of cells along the axis.
     */
    struct PhasedTranslation
    {
        Perm                              perm;
        std::vector<std::complex<double>> phase;
    };

    /**
     * @brief All pure translations of a 2D torus.
     * @details Site = cell * sites_per_cell + sublattice, cell = x + Lx * y.
     * The element with shifts (tx, ty) sits at index tx * Ly + ty.
     * @param Lx Cells along x.
     * @param Ly Cells along y.
     * @param sites_per_cell Sites per unit cell.
     * @returns Lx * Ly permutations (new_site = p[old_site]).
     */
    [[nodiscard]] std::vector<Perm> translation_perms(std::size_t Lx, std::size_t Ly, std::size_t sites_per_cell);

    /**
     * @brief Unit-cell translation along one axis with the boundary phase.
     * @details Follows the method translation_generator of the Python package general_lattice.
     * Site = cell * sites_per_cell + sublattice, cell = x + Lx * (y + Ly * z).
     * @param Lx Cells along x.
     * @param Ly Cells along y.
     * @param Lz Cells along z.
     * @param sites_per_cell Sites per unit cell.
     * @param axis Translation axis (0 = x, 1 = y, 2 = z).
     * @param flux Boundary flux along the axis, in radians.
     * @returns The permutation and the per-site phase exp(-i flux) at the wrap.
     */
    [[nodiscard]] PhasedTranslation phased_translation(std::size_t Lx, std::size_t Ly, std::size_t Lz, std::size_t sites_per_cell, std::size_t axis, double flux);

    //! D4 point group of an Lx x Lx square torus. Returns the identity only if Lx != Ly.
    [[nodiscard]] std::vector<Perm> point_group_perms_square(std::size_t Lx, std::size_t Ly);

    //! Translations, optionally composed with the D4 point group (Bravais square cells only).
    [[nodiscard]] std::vector<Perm> space_group_perms(std::size_t Lx, std::size_t Ly, std::size_t sites_per_cell, bool full_point_group);

    //! Cayley table: entry (i, j) is the index of g_i^{-1} g_j. Throws if the set is not closed.
    [[nodiscard]] std::vector<std::vector<uint32_t>> cayley_table(const std::vector<Perm>& perms);
}

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
