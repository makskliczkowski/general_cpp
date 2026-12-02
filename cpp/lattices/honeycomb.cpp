/******************************************************************************
 *
 *  @file cpp/lattices/honeycomb.cpp
 *  @brief Implementations for the Honeycomb class.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/
#include "../../src/lattices/honeycomb.h"

#include <algorithm>
#include <limits>

// ####################################################################################################

Honeycomb::Honeycomb(int Lx, int Ly, int Lz, int dim, int _BC)
    : Lx(Lx), Ly(Ly), Lz(Lz)
{
    this->dim   = dim;
    this->_BC   = static_cast<BoundaryConditions>(_BC);
    this->type_ = LatticeTypes::HON;
    this->type  = SSTR(getSTR_LatticeTypes(this->type_));

    // fix sites depending on _BC
    switch (this->dim)
    {
    case 1:
        this->Ly            = 1;
        this->Lz            = 1;
        this->nnForward     = { 0 };
        this->nnnForward    = { 0 };
        break;
    case 2:
        this->Lz            = 1;
        this->nnForward     = { 0, 1, 2 };  // this may change as it depends on the lattice site % 2
        this->nnnForward    = { 0, 1, 2 };  // this may change as it depends on the lattice site % 2
        break;
    default:
        break;
    }

    // we take 2 * Ly because of the fact that we have two elements in one elementary cell always
    this->Ns = 2 * this->Lx * this->Ly * this->Lz;

    // neighbors
    Lattice::calculate_nn();
    Lattice::calculate_nnn();

    // coordinates
    this->calculate_coordinates();
    this->calculate_spatial_norm();


    this->a1    = arma::vec({ sqrt(3) * this->a / 2.0, 3 * this->a / 2.0, 0 });
    this->a2    = arma::vec({ -sqrt(3) * this->a / 2.0, 3 * this->a / 2.0, 0 });
    this->a3    = arma::vec({ 0, 0, this->c });

    this->kVec  = arma::mat(this->Lx * this->Ly * this->Lz, 3, arma::fill::zeros);
    this->rVec  = arma::mat(this->Lx * this->Ly * this->Lz, 3, arma::fill::zeros);

    //! make vectors
    this->calculate_kVec();
    this->calculate_rVec();
}

// ####################################################################################################

/*
* @brief returns the nn for a given direction argument at a given lattice site.
* The direction argument selects the neighbor slot, not a Cartesian direction:
* X - slot 0 (z-type bond)
* Y - slot 1 (y-type bond)
* Z - slot 2 (x-type bond)
* @param _site - lattice site
* @param d - direction
* @return nn[_site][d]
*/
int Honeycomb::get_nn(int _site, direction d) const
{
    switch (d)
    {
    case direction::X:
        return this->nn[_site][0];
    case direction::Y:
        return this->nn[_site][1];
    case direction::Z:
        return this->nn[_site][2];
    default:
        return 0;
    }
}

// ####################################################################################################

/*
* @brief returns the real space vector for given multipliers of the primitive vectors
*/
arma::vec Honeycomb::getRealVec(int x, int y, int z) const
{
    return x * this->a1 + y * this->a2 + z * this->a3;
}

// ####################################################################################################

void Honeycomb::calculate_nn(bool pbcx, bool pbcy, bool pbcz)
{
    auto _bcfun = [](int _i, int _L, bool _pbc) -> int
    {
        if(_pbc)
        {
            return modEUC<int>(_i, _L);
        }
        else
        {
            return (_i >= _L) ? -1 : ((_i < 0) ? -1 : _i);
        }
    };

    switch (this->dim)
    {
    case 1:
        {
            this->nn = v_2d<int>(this->Ns, v_1d<int>(2, 0));
            this->nnF = v_2d<int>(this->Ns, v_1d<int>(1, 0));
            for (int i = 0; i < this->Ns; i++)
            {
                this->nn[i][0] = _bcfun(i + 1, this->Lx, pbcx);
                this->nn[i][1] = _bcfun(i - 1, this->Lx, pbcx);
                // forward
                this->nnF[i][0] = this->nn[i][0];
            }
        }
        break;
    case 2:
        {
            // z, y, x
            this->nn = v_2d<int>(this->Ns, v_1d<int>(3, 0));
            this->nnF = v_2d<int>(this->Ns, v_1d<int>(3, 0));
            for (int i = 0; i < this->Ns; ++i)
            {


                // get the site on the SQUARE LATTICE that encapsulates the honeycomb lattice (two nodes in one elementary cell)
                int n   = i / 2;    // n is the site on the square lattice
                int r   = i % 2;    // 0 or 1  - 0 is the first node in the elementary cell, 1 is the second node in the elementary cell
                int X   = n % this->Lx;
                int Y   = n / this->Lx;
                const bool _even = (r == 0);

                // z bond
                {
                    int Yprime      = _even ? _bcfun(Y - 1, this->Ly, pbcy) : _bcfun(Y + 1, this->Ly, pbcy);

                    if(Yprime == -1)
                    {
                        this->nn[i][0] = -1;
                    }
                    else
                    {
                        this->nn[i][0]  = (Yprime * this->Lx + X) * 2 + ((r == 0));
                    }

                    this->nnF[i][0] = !_even ? this->nn[i][0] : -1;
                }
                // y bond - when i % 2 == 1 - we go right and when i % 2 == 0 we go left
                {
                    int Xprime      = _even ? _bcfun(X - 1, this->Lx, pbcx) : _bcfun(X + 1, this->Lx, pbcx);

                    if(Xprime == -1)
                    {
                        this->nn[i][1]  = -1;
                    }
                    else
                    {
                        this->nn[i][1]  = (Y * this->Lx + Xprime) * 2 + ((r == 0));
                    }

                    this->nnF[i][1] = !_even ? this->nn[i][1] : -1;
                }
                // x bond is always in the same cell
                {
                    this->nn[i][2]  = _even ? i + 1 : i - 1;
                    this->nnF[i][2] = _even ? this->nn[i][2] : -1;
                }
            }
        }
        break;
    case 3:
        // in addition we have the z direction
        this->nn = v_2d<int>(this->Ns, v_1d<int>(5, 0));

        for (int i = 0; i < this->Ns; ++i)
        {
            // get the site on the SQUARE LATTICE that encapsulates the honeycomb lattice (two nodes in one elementary cell)
            int n   = i / 2;    // n is the site on the square lattice
            int r   = i % 2;    // 0 or 1  - 0 is the first node in the elementary cell, 1 is the second node in the elementary cell
            int X   = n % this->Lx;
            int Y   = n / this->Lx;
            int Z   = n / (this->Lx * this->Ly);

            // z bond
            {
                int Yprime      = (r == 0) ? _bcfun(Y - 1, this->Ly, pbcy) : _bcfun(Y + 1, this->Ly, pbcy);
                this->nn[i][0]  = (Yprime * this->Lx + X) * 2 + ((r == 0));
            }
            // y bond - when i % 2 == 1 - we go right and when i % 2 == 0 we go left
            {
                int Xprime      = (r == 0) ? _bcfun(X - 1, this->Lx, pbcx) : _bcfun(X + 1, this->Lx, pbcx);
                this->nn[i][1]  = (Y * this->Lx + Xprime) * 2 + ((r == 0));
            }
            // x bond is always in the same cell
            {
                this->nn[i][2]  = (r == 0) ? i + 1 : i - 1;
            }

            // z top
            {
                int Zprime      = _bcfun(Z + 1, this->Lz, pbcz);
                this->nn[i][3]  = _bcfun(Zprime * this->Lx * this->Ly + Y * this->Lx + X, this->Ns, true);
            }

            // z bottom
            {
                int Zprime      = _bcfun(Z - 1, this->Lz, pbcz);
                this->nn[i][4]  = _bcfun(Zprime * this->Lx * this->Ly + Y * this->Lx + X, this->Ns, true);
            }
        }
        break;
    default:
        break;
    }
    stoutd(this->nn);
}

// ####################################################################################################

/*
* @brief Returns real space coordinates from a lattice site number
*/
void Honeycomb::calculate_coordinates()
{
    const int LxLy = Lx * Ly;
    this->coord = v_2d<int>(this->Ns, v_1d<int>(3, 0));
    // we must categorize elements by pairs
    for (uint i = 0; i < Ns; i++)
    {
        this->coord[i][0] = (int(1.0 * i / 2.0)) % Lx;                      // x axis coordinate
        this->coord[i][1] = (int(1.0 * i / (2.0 * Lx))) % Ly;               // y axis coordinate
        this->coord[i][2] = (int(1.0 * i / (LxLy))) % Lz;                   // z axis coordinate

        // we calculate the big Y that is enumerated normally accordingly and then calculate the small y which is twice bigger or twice bigger + 1
        if(i % 2 == 0)
        {
            this->coord[i][1] = this->coord[i][1] * 2;
        }
        else
        {
            this->coord[i][1] = this->coord[i][1] * 2 + 1;
        }

        //stout << VEQ(i) << "->(" << this->coordinates[i][0] << "," << this->coordinates[i][1] << "," << this->coordinates[i][2] << ")\n";
    }


}

/*
* @brief calculates the matrix of all k vectors
*/
void Honeycomb::calculate_kVec()
{
    const auto two_pi_over_Lx = TWOPI / Lx / a;
    const auto two_pi_over_Ly = TWOPI / Ly / a;
    const auto two_pi_over_Lz = TWOPI / Lz / c;

    const arma::vec b1 = { 1. / sqrt(3), 1. / 3., 0 };
    const arma::vec b2 = { -1. / sqrt(3), 1. / 3., 0 };
    const arma::vec b3 = { 0, 0, 1 };

    for (int qx = 0; qx < Lx; qx++)
    {
        double kx = -PI + two_pi_over_Lx * qx;
        for (int qy = 0; qy < Ly; qy++)
        {
            double ky = -PI + two_pi_over_Ly * qy;
            for (int qz = 0; qz < Lz; qz++)
            {
                double kz = -PI + two_pi_over_Lz * qz;
                uint iter = qz * (Lx * Ly) + qy * Lx + qx;
                this->kVec.row(iter) = (kx * b1 + ky * b2 + kz * b3).st();
            }
        }
    }

}

void Honeycomb::calculate_rVec()
{
    for (int x = 0; x < this->Lx; x++)
    {
        for (int y = 0; y < this->Ly; y++)
        {
            for (int z = 0; z < this->Lz; z++)
            {
                const auto _iter = z * (this->Lx * this->Ly) + y * this->Lx + x;
                this->rVec.row(_iter) = this->getRealVec(x, y, z).st();
            }
        }
    }
}

// ####################################################################################################'

/**
* @brief Get the flux sites (the hexagon) that starts at the B site of the cell (X, Y, Z).
*
* The walk follows the neighbor slots 0 (z bond), 2 (x bond), 1 (y bond), 0, 2 and
* the sixth bond, slot 1, must return to the start. See Lattice::hexagon_from_cell.
*
* @param X Cell coordinate along x.
* @param Y Cell coordinate along y.
* @param Z Cell coordinate along z.
* @return v_1d<uint> The six sites in ring order:
* - the B site of the cell,
* - A of (X, Y + 1) (z bond),
* - B of (X, Y + 1) (x bond),
* - A of (X + 1, Y + 1) (y bond),
* - B of (X + 1, Y) (z bond),
* - A of (X + 1, Y) (x bond).
* The list is empty if the ring is not closed.
*/
v_1d<uint> Honeycomb::get_flux_sites(int X, int Y, int Z) const
{
    return this->hexagon_from_cell(X, Y, Z);
}

// ####################################################################################################

v_2d<uint> Honeycomb::get_plaquettes() const
{
    return this->get_plaquettes(!(this->is_periodic_x() && this->is_periodic_y()));
}

// ####################################################################################################

v_2d<uint> Honeycomb::get_plaquettes(bool open_bc) const
{
    v_2d<uint> _plaquettes;
    if(this->dim < 2)
    {
        return _plaquettes;
    }

    for (int _z = 0; _z < this->Lz; ++_z)
    {
        for (int _y = 0; _y < this->Ly; ++_y)
        {
            for (int _x = 0; _x < this->Lx; ++_x)
            {
                const auto _ring = this->get_flux_sites(_x, _y, _z);
                if(_ring.empty())
                {
                    continue;
                }

                if (open_bc)
                {
                    // a hexagon that does not wrap spans at most one cell along each axis
                    bool _wraps = false;
                    for (int _ax = 0; _ax < 2; ++_ax)
                    {
                        int _lo = std::numeric_limits<int>::max();
                        int _hi = std::numeric_limits<int>::min();
                        for (const uint _site : _ring)
                        {
                            const int _c = this->cell_coordinates(_site)[_ax];
                            _lo = std::min(_lo, _c);
                            _hi = std::max(_hi, _c);
                        }
                        _wraps = _wraps || (_hi - _lo > 1);
                    }
                    if(_wraps)
                    {
                        continue;
                    }
                }
                _plaquettes.push_back(_ring);
            }
        }
    }
    return _plaquettes;
}

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
