/******************************************************************************
 *
 *  @file src/lattices/regions.h
 *  @brief Site selections of a lattice: graph shells, graph balls, disks, sublattices.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @details Every function returns the selected site indices in ascending order.
 *  Graph distances count nearest-neighbor bonds of the neighbor table nn, and
 *  open-boundary gaps (-1) are not traversed.
 *
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

#include "lattices.h"

#include <vector>

namespace lattices::regions
{
    /**
     * @brief Sites at shortest-path distance exactly `distance` from a site.
     * @details Breadth-first search over nearest-neighbor bonds. Follows the
     * method graph_shell of the Python package general_lattice. The shell is empty
     * when no site lies at that distance.
     * @throws std::out_of_range if the site is outside the lattice.
     */
    [[nodiscard]] std::vector<uint> graph_shell(const Lattice& lat, uint site, uint distance);

    /**
     * @brief Sites within shortest-path distance `depth` of a site, the site included.
     * @details Follows the method region_graph_ball of the Python package general_lattice.
     * @throws std::out_of_range if the site is outside the lattice.
     */
    [[nodiscard]] std::vector<uint> graph_ball(const Lattice& lat, uint center, uint depth);

    /**
     * @brief Sites within Euclidean distance `radius` of the position of a site, boundary included.
     * @details Site positions are Lattice::site_position. No tolerance is applied
     * at the boundary. Follows the method region_disk of the Python package
     * general_lattice.
     * @param pbc If true, use the minimum-image displacement of the lattice.
     */
    [[nodiscard]] std::vector<uint> disk(const Lattice& lat, uint center, double radius, bool pbc = false);

    //! Same as above, for a center given as a Cartesian position (three components).
    [[nodiscard]] std::vector<uint> disk(const Lattice& lat, const arma::vec& center, double radius, bool pbc = false);

    //! All sites of the sublattice `sub`. Follows the method region_sublattice of general_lattice.
    [[nodiscard]] std::vector<uint> sublattice(const Lattice& lat, uint sub);
}

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
