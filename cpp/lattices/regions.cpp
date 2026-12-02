/******************************************************************************
 *
 *  @file cpp/lattices/regions.cpp
 *  @brief Implementations of the lattice site selections.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/
#include "../../src/lattices/regions.h"

#include <stdexcept>

namespace lattices::regions
{
    namespace
    {
        // graph distance of every site from `site`, -1 beyond max_depth or if unreachable
        std::vector<int> bfs_levels(const Lattice& lat, uint site, uint max_depth)
        {
            if(site >= lat.get_Ns())
            {
                throw std::out_of_range("Region site outside the lattice.");
            }

            std::vector<int> level(lat.get_Ns(), -1);
            level[site] = 0;
            std::vector<uint> frontier = { site };
            for (uint depth = 1; depth <= max_depth && !frontier.empty(); ++depth)
            {
                std::vector<uint> next;
                for (const uint s : frontier)
                {
                    for (uint slot = 0; slot < lat.get_nn(int(s)); ++slot)
                    {
                        const int nei = lat.get_nn(int(s), int(slot));
                        if(lat.wrong_nei(nei) || level[nei] >= 0)
                        {
                            continue;
                        }
                        level[nei] = int(depth);
                        next.push_back(uint(nei));
                    }
                }
                frontier = std::move(next);
            }
            return level;
        }
    }

    // ####################################################################################

    std::vector<uint> graph_shell(const Lattice& lat, uint site, uint distance)
    {
        const auto level = bfs_levels(lat, site, distance);
        std::vector<uint> shell;
        for(uint s = 0; s < level.size(); ++s)
        {
            if(level[s] == int(distance))
            {
                shell.push_back(s);
            }
        }
        return shell;
    }

    // ####################################################################################

    std::vector<uint> graph_ball(const Lattice& lat, uint center, uint depth)
    {
        const auto level = bfs_levels(lat, center, depth);
        std::vector<uint> ball;
        for(uint s = 0; s < level.size(); ++s)
        {
            if(level[s] >= 0)
            {
                ball.push_back(s);
            }
        }
        return ball;
    }

    // ####################################################################################

    std::vector<uint> disk(const Lattice& lat, const arma::vec& center, double radius, bool pbc)
    {
        if(center.n_elem != 3)
        {
            throw std::invalid_argument("Disk center must have three Cartesian components.");
        }

        std::vector<uint> inside;
        for (uint s = 0; s < lat.get_Ns(); ++s)
        {
            arma::vec d = lat.site_position(s) - center;
            if(pbc)
            {
                d = lat.minimum_image(d);
            }
            if(arma::norm(d) <= radius)
            {
                inside.push_back(s);
            }
        }
        return inside;
    }

    // ####################################################################################

    std::vector<uint> disk(const Lattice& lat, uint center, double radius, bool pbc)
    {
        if(center >= lat.get_Ns())
        {
            throw std::out_of_range("Region site outside the lattice.");
        }
        return disk(lat, lat.site_position(center), radius, pbc);
    }

    // ####################################################################################

    std::vector<uint> sublattice(const Lattice& lat, uint sub)
    {
        std::vector<uint> sites;
        for(uint s = 0; s < lat.get_Ns(); ++s)
        {
            if(lat.get_Sublattice(s) == sub)
            {
                sites.push_back(s);
            }
        }
        return sites;
    }
}

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
