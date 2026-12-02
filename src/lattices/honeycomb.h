/******************************************************************************
 *
 *  @file src/lattices/honeycomb.h
 *  @brief Honeycomb lattice class declaration.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

#include "lattices.h"

/**
 * @brief Honeycomb lattice with two sites per cell.
 * @details Site = 2 (x + Lx y) + sublattice, sublattice 0 = A, 1 = B. Primitive
 * vectors a1 = (sqrt(3)/2, 3/2, 0) a and a2 = (-sqrt(3)/2, 3/2, 0) a, with the bond
 * length a. The B site sits at (a1 + a2) / 3 from the A site of its cell. Neighbor
 * slots (nn): {0: z-type bond, 1: y-type bond, 2: x-type bond} as in the Kitaev
 * model. The B site of cell (x, y) bonds to A of (x, y + 1) in slot 0, to A of
 * (x + 1, y) in slot 1 and to A of (x, y) in slot 2. The forward bonds are those
 * that start at the B site. Wave vectors start at -pi per axis.
 */
class Honeycomb : public Lattice
{
private:
    int Lx;
    int Ly;
    int Lz;

    double a = 1;
    double c = 1;

public:
    ~Honeycomb()
    {
        LOGINFOG(this->get_info() + " is destroyed.", LOG_TYPES::DEBUG, 3);
    }
    Honeycomb()             = default;
    Honeycomb(int Lx, int Ly = 1, int Lz = 1, int dim = 1, int _BC = 0);

    // GETTERS
    int get_Lx()                                        const override
    {
        return this->Lx;
    };
    int get_Ly()                                        const override
    {
        return this->Ly;
    };
    int get_Lz()                                        const override
    {
        return this->Lz;
    };
    int getNorm(int x, int y, int z)                    const override
    {
        return this->spatialNorm[x][y][z];
    };
    int get_nn(int _site, direction d)                  const override;
    arma::vec getRealVec(int x, int y, int z)           const override;
    arma::vec get_basis_vector(uint sub)                const override
    {
        return sub == 0 ? arma::vec(3, arma::fill::zeros) : (this->a1 + this->a2) / 3.0;
    };
    uint get_Sublattice(uint site)                      const override
    {
        return site % 2;
    };
    uint get_SitesPerCell()                             const override
    {
        return 2;
    };

    // GETTERS NEIGHBORS
    v_1d<uint> get_nn_ForwardNum(int site, v_1d<uint>) const override
    {
        if(this->dim == 1 || site % 2 == 0)
        {
            return {0};
        }
        else
        {
            return {1, 2};
        }
    };
    v_1d<uint> get_nnn_ForwardNum(int site, v_1d<uint>) const override
    {
        if(this->dim == 1 || site % 2 == 0)
        {
            return {0};
        }
        else
        {
            return {1, 2};
        }
    };
    uint get_nn_ForwardNum(int site, int num)           const override
    {
        return this->nnForward[num];
    };
    uint get_nnn_ForwardNum(int site, int num)          const override
    {
        return this->nnnForward[num];
    };

    // CALCULATORS
    void calculate_nn(bool pbcx, bool pbcy, bool pbcz)  override final;
    void calculate_nnn(bool pbcx, bool pbcy, bool pbcz) override final
    {
    };
    void calculate_coordinates()                        override final;

    // SYMMETRIES
    t_3d<int> getNumElems() override
    {
        return std::make_tuple(2 * this->Lx - 1, 4 * this->Ly - 1, 2 * this->Lz - 1);
    }

    t_3d<int> get_sym_pos(int x, int y, int z) override
    {
        return std::make_tuple(x + Lx - 1, y + 2 * Ly - 1, z + Lz - 1);
    }

    t_3d<int> get_sym_pos_inv(int x, int y, int z) override
    {
        return std::make_tuple(x - (Lx - 1), y - (2 * Ly - 1), z - (Lz - 1));
    }

    bool symmetry_checker(int xx, int yy, int zz) override
    {
        return true;
    };
private:
    void calculate_kVec() override;
    void calculate_rVec() override;
public:
    /**
     * @brief Sites of the hexagon that starts at the B site of the cell (X, Y, Z).
     * @details Ring order: B, A of (X, Y + 1), B of (X, Y + 1), A of (X + 1, Y + 1),
     * B of (X + 1, Y), A of (X + 1, Y). Cell offsets wrap under periodic boundaries.
     * @return The six sites, or an empty list for a cell outside the lattice, an
     * open boundary that cuts the hexagon, or an extent too small to close it.
     */
    v_1d<uint> get_flux_sites(int X, int Y, int Z) const override final;

    /**
     * @brief All hexagonal plaquettes, one per cell, as rings of six sites.
     * @details Ring order and start site as in get_flux_sites. Follows the method
     * calculate_plaquettes of the Python package general_lattice. Hexagons that
     * are not closed (open boundary, small extent) are left out.
     * @param open_bc If true, keep only the hexagons that do not wrap around a
     * periodic boundary (cell coordinates within one cell of each other).
     */
    [[nodiscard]] v_2d<uint> get_plaquettes(bool open_bc) const;

    //! Plaquettes with open_bc = true unless both x and y are periodic.
    [[nodiscard]] v_2d<uint> get_plaquettes() const;
};

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
