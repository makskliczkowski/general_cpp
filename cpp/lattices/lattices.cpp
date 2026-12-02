/******************************************************************************
 *
 *  @file cpp/lattices/lattices.cpp
 *  @brief Implementations for the base Lattice class methods.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/
#include "../../src/lattices/lattices.h"
#include "../../src/algebra/lin_alg.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

// ####################################################################################################

std::string Lattice::get_info() const
{
    std::string _inf;
    strSeparatedP(_inf,
        ',',
        3,
        this->type,
        getSTR_BoundaryConditions(this->_BC),
        VEQV(d, this->dim),
        VEQ(Ns),
        VEQV(Lx, this->get_Lx()),
        VEQV(Ly, this->get_Ly()),
        VEQV(Lz, this->get_Lz()));
    return _inf;
}

// ####################################################################################################

/*
* @brief calculates the nearest neighbors
*/
void Lattice::calculate_nn()
{
    switch (this->_BC)
    {
    case BoundaryConditions::PBC:
        this->calculate_nn_pbc();
        break;
    case BoundaryConditions::OBC:
        this->calculate_nn_obc();
        break;
    case BoundaryConditions::MBC:
        this->calculate_nn_mbc();
        break;
    case BoundaryConditions::SBC:
        this->calculate_nn_sbc();
        break;
    default:
        this->calculate_nn_pbc();
        break;
    }
    LOGINFOG("Created NN. Using: " + SSTR(getSTR_BoundaryConditions(this->_BC)), LOG_TYPES::INFO, 2);
}

// ####################################################################################################

/*
* @brief calculates the next nearest neighbors
*/
void Lattice::calculate_nnn()
{
    switch (this->_BC)
    {
    case 0:
        this->calculate_nnn_pbc();
        break;
    case BoundaryConditions::OBC:
        this->calculate_nnn_obc();
        break;
    default:
        this->calculate_nnn_pbc();
        break;
    }
    LOGINFOG("Created NNN. Using: " + SSTR(getSTR_BoundaryConditions(this->_BC)), LOG_TYPES::INFO, 2);
}

// ####################################################################################################

/*
* @brief calculates the spatial repetition of difference between the lattice sites considering _BC and enumeration
*/
void Lattice::calculate_spatial_norm()
{
    // spatial norm
    auto [x_n, y_n, z_n]    = this->getNumElems();
    this->spatialNorm       = SPACE_VEC(x_n, y_n, z_n, int);

    // go through the lattice sites
    for (uint i = 0; i < this->Ns; i++)
    {
        for (uint j = 0; j < this->Ns; j++)
        {
            // calculate the coordinates of two site difference
            const auto [xx, yy, zz]     = this->getSiteDifference(i, j);
            auto [a, b, c]              = this->get_sym_pos(xx, yy, zz);
            spatialNorm[a][b][c]++;
        }
    }
}

// ####################################################################################################

/*
* @brief gets the neighbor from a given lat_site lattice site at corr_len length
*/
int Lattice::get_nei(int lat_site, int corr_len) const
{
    switch (this->_BC)
    {
    case BoundaryConditions::PBC:
        return modEUC<int>(lat_site + corr_len, this->Ns);
        break;
    case BoundaryConditions::OBC:
        return uint(lat_site + corr_len) > this->Ns ? -1 : (lat_site + corr_len);
        break;
    default:
        return modEUC<int>(lat_site + corr_len, this->Ns);
    }
}

// ####################################################################################################

/**
* @brief Collect all forward bonds of the lattice.
* @details Iterates the forward neighbor table nnF; slot index becomes the
* bond type (square {0:+x, 1:+y, 2:+z}, honeycomb Kitaev {0:z, 1:y, 2:x}).
* Slots holding -1 (no forward bond, open boundary) are skipped.
* @returns vector of (from, to, type) forward bonds
*/
v_1d<LatticeBond> Lattice::get_bonds() const
{
    v_1d<LatticeBond> _bonds;
    _bonds.reserve(this->Ns * 2);

    for (uint i = 0; i < this->Ns; ++i)
    {
        if(i >= this->nnF.size())
        {
            break;
        }
        for (uint _slot = 0; _slot < this->nnF[i].size(); ++_slot)
        {
            const int _nei = this->nnF[i][_slot];
            if(_nei >= 0 && _nei < int(this->Ns))
            {
                _bonds.push_back(LatticeBond{ i, uint(_nei), int(_slot) });
            }
        }
    }
    return _bonds;
}

// ####################################################################################################

/*
* @brief Number of valid nearest neighbors of a site (the coordination number).
* Open-boundary missing neighbors (stored as -1) are not counted.
*/
uint Lattice::coordination_number(int _site) const
{
    if(_site < 0 || _site >= int(this->Ns) || uint(_site) >= this->nn.size())
    {
        return 0;
    }
    uint _count = 0;
    for(const int _nei : this->nn[_site])
    {
        if(_nei >= 0 && _nei < int(this->Ns))
        {
            ++_count;
        }
    }
    return _count;
}

// ####################################################################################################

/*
* @brief Symmetric nearest-neighbor adjacency matrix A (Ns x Ns): A(i,j)=1 when
* sites i and j are nearest neighbors, else 0. Built from the forward bonds and
* symmetrized, so each undirected edge is set exactly once per direction.
*/
arma::SpMat<double> Lattice::adjacency_matrix() const
{
    arma::SpMat<double> _A(this->Ns, this->Ns);
    for (const auto& _bond : this->get_bonds())
    {
        _A(_bond.from, _bond.to) = 1.0;
        _A(_bond.to, _bond.from) = 1.0;
    }
    return _A;
}

// ####################################################################################################

/*
* @brief Sublattice index of every site (site = cell * sites_per_cell + sublattice).
* For a two-site unit cell this is the bipartite (A/B) class.
*/
v_1d<uint> Lattice::sublattice_partition() const
{
    v_1d<uint> _partition(this->Ns);
    for(uint _i = 0; _i < this->Ns; ++_i)
    {
        _partition[_i] = this->get_Sublattice(_i);
    }
    return _partition;
}

// ####################################################################################################

namespace
{
    // total boundary phase exp(i w . flux) of a winding w
    cpx winding_phase(const std::array<int, 3>& _w, const double (&_flux)[3])
    {
        const double _accum = _w[0] * _flux[0] + _w[1] * _flux[1] + _w[2] * _flux[2];
        return _accum != 0.0 ? std::exp(cpx(0.0, _accum)) : cpx(1.0, 0.0);
    }
}

/*
* @brief Cell winding of the bond i -> j. Axis a is +1 if the bond wraps
* forward (last cell layer to the first), -1 if it wraps backward, else 0.
* A wrap is a jump of more than half the extent in the cell coordinate.
*/
std::array<int, 3> Lattice::bond_winding(uint i, uint j) const
{
    if(i >= this->Ns || j >= this->Ns)
    {
        throw std::out_of_range("Bond site outside the lattice.");
    }
    if(std::find(this->nn[i].begin(), this->nn[i].end(), int(j)) == this->nn[i].end())
    {
        throw std::invalid_argument("Sites are not nearest neighbors.");
    }

    const auto _ci              = this->cell_coordinates(i);
    const auto _cj              = this->cell_coordinates(j);
    const int _L[3]             = { this->get_Lx(), this->get_Ly(), this->get_Lz() };
    const bool _periodic[3]     = { this->is_periodic_x(), this->is_periodic_y(), this->is_periodic_z() };

    std::array<int, 3> _w       = { 0, 0, 0 };
    for (int _ax = 0; _ax < 3; ++_ax)
    {
        if(!_periodic[_ax])
        {
            continue;
        }
        const int _d = _cj[_ax] - _ci[_ax];
        if(2 * std::abs(_d) > _L[_ax])
        {
            _w[_ax] = _d > 0 ? -1 : 1;
        }
    }
    return _w;
}

// ####################################################################################################

v_1d<std::array<int, 3>> Lattice::bond_windings() const
{
    const auto _bonds = this->get_bonds();
    v_1d<std::array<int, 3>> _windings;
    _windings.reserve(_bonds.size());
    for(const auto& _bond : _bonds)
    {
        _windings.push_back(this->bond_winding(_bond.from, _bond.to));
    }
    return _windings;
}

// ####################################################################################################

/*
* @brief Peierls flux phases for twisted boundary conditions. Each forward bond
* (i -> j, in get_bonds() order) carries exp(i * w . flux), with w the winding
* of the bond. Bonds that do not wrap carry phase 1.
*/
arma::cx_vec Lattice::boundary_flux_phases(double _flux_x, double _flux_y, double _flux_z) const
{
    const auto _windings        = this->bond_windings();
    const double _flux[3]       = { _flux_x, _flux_y, _flux_z };
    arma::cx_vec _phases(_windings.size(), arma::fill::ones);
    for(std::size_t _b = 0; _b < _windings.size(); ++_b)
    {
        _phases(_b) = winding_phase(_windings[_b], _flux);
    }
    return _phases;
}

// ####################################################################################################

arma::cx_mat Lattice::hopping_matrix_with_flux(double _flux_x, double _flux_y, double _flux_z) const
{
    const double _flux[3]       = { _flux_x, _flux_y, _flux_z };
    arma::cx_mat _H(this->Ns, this->Ns, arma::fill::zeros);
    for (uint _i = 0; _i < this->Ns; ++_i)
    {
        for (const int _nei : this->nn[_i])
        {
            if(this->wrong_nei(_nei) || uint(_nei) == _i)
            {
                continue;
            }
            _H(_i, _nei) = winding_phase(this->bond_winding(_i, uint(_nei)), _flux);
        }
    }
    return _H;
}

// ####################################################################################################

LatticeSym::PhasedTranslation Lattice::get_phased_translation(std::size_t axis, double flux) const
{
    const bool _periodic[3] = { this->is_periodic_x(), this->is_periodic_y(), this->is_periodic_z() };
    if(axis >= this->dim || !_periodic[axis])
    {
        throw std::invalid_argument("Translation requires an active periodic direction.");
    }
    return LatticeSym::phased_translation(
        static_cast<std::size_t>(this->get_Lx()),
        static_cast<std::size_t>(this->get_Ly()),
        static_cast<std::size_t>(this->get_Lz()),
        static_cast<std::size_t>(this->get_SitesPerCell()),
        axis,
        flux);
}

// ####################################################################################################

std::array<int, 3> Lattice::cell_coordinates(uint site) const
{
    const int _cell = int(site / this->get_SitesPerCell());
    const int _Lx   = this->get_Lx();
    const int _Ly   = this->get_Ly();
    return { _cell % _Lx, (_cell / _Lx) % _Ly, _cell / (_Lx * _Ly) };
}

// ####################################################################################################

arma::vec Lattice::site_position(uint site) const
{
    const auto _c = this->cell_coordinates(site);
    return this->getRealVec(_c[0], _c[1], _c[2]) + this->get_basis_vector(site % this->get_SitesPerCell());
}

// ####################################################################################################

arma::mat Lattice::primitive_vectors() const
{
    if(this->a1.n_elem != 3 || this->a2.n_elem != 3 || this->a3.n_elem != 3)
    {
        throw std::logic_error("Primitive vectors are not set.");
    }
    arma::mat _A(3, 3);
    _A.col(0) = this->a1;
    _A.col(1) = this->a2;
    _A.col(2) = this->a3;
    return _A;
}

// ####################################################################################################

arma::mat Lattice::reciprocal_vectors() const
{
    return static_cast<double>(TWOPI) * arma::inv(this->primitive_vectors()).t();
}

// ####################################################################################################

/*
* @brief Shortest image of a vector under the periodic supercell vectors.
* With P the matrix of the active supercell vectors and c = pinv(P) d the
* fractional coefficients, the rounded shift gives a first image. Every image
* with a norm not above it has coefficients within radius * |row_k(pinv(P))|
* of c_k, which bounds the search.
*/
arma::vec Lattice::minimum_image(const arma::vec& _d) const
{
    if(_d.n_elem != 3)
    {
        throw std::invalid_argument("Displacement must have three Cartesian components.");
    }

    const int _L[3]             = { this->get_Lx(), this->get_Ly(), this->get_Lz() };
    const bool _periodic[3]     = { this->is_periodic_x(), this->is_periodic_y(), this->is_periodic_z() };
    const arma::mat _A          = this->primitive_vectors();

    std::vector<uint> _active;
    for(uint _ax = 0; _ax < 3 && _ax < this->dim; ++_ax)
    {
        if(_periodic[_ax])
        {
            _active.push_back(_ax);
        }
    }
    if(_active.empty())
    {
        return _d;
    }

    const uint _n = uint(_active.size());
    arma::mat _P(3, _n);
    for(uint _k = 0; _k < _n; ++_k)
    {
        _P.col(_k) = _L[_active[_k]] * _A.col(_active[_k]);
    }

    const arma::mat _dual       = arma::pinv(_P);
    const arma::vec _frac       = _dual * _d;
    const arma::vec _rounded    = arma::round(_frac);
    const arma::vec _initial    = _d - _P * _rounded;
    const double _radius        = arma::norm(_P * (_frac - _rounded));

    std::vector<int> _bound(_n);
    std::vector<int> _corr(_n);
    for (uint _k = 0; _k < _n; ++_k)
    {
        _bound[_k]  = int(std::ceil(0.5 + _radius * arma::norm(_dual.row(_k))));
        _corr[_k]   = -_bound[_k];
    }

    arma::vec _best             = _initial;
    double _best_sq             = arma::dot(_best, _best);
    while (true)
    {
        arma::vec _cand         = _initial;
        for(uint _k = 0; _k < _n; ++_k)
        {
            _cand -= double(_corr[_k]) * _P.col(_k);
        }
        const double _sq        = arma::dot(_cand, _cand);
        if (_sq < _best_sq)
        {
            _best       = _cand;
            _best_sq    = _sq;
        }
        // odometer increment over the shift box
        uint _k = 0;
        for (; _k < _n; ++_k)
        {
            if(++_corr[_k] <= _bound[_k])
            {
                break;
            }
            _corr[_k] = -_bound[_k];
        }
        if(_k == _n)
        {
            break;
        }
    }
    return _best;
}

// ####################################################################################################

arma::vec Lattice::minimum_image_displacement(uint i, uint j) const
{
    if(i >= this->Ns || j >= this->Ns)
    {
        throw std::out_of_range("Displacement site outside the lattice.");
    }
    return this->minimum_image(this->site_position(j) - this->site_position(i));
}

// ####################################################################################################

double Lattice::minimum_image_distance(uint i, uint j) const
{
    return arma::norm(this->minimum_image_displacement(i, j));
}

// ####################################################################################################

/**
* @brief See the declaration. Walks the slots 0, 2, 1, 0, 2 from the B site of
* the cell and checks that slot 1 returns to the start.
*/
v_1d<uint> Lattice::hexagon_from_cell(int X, int Y, int Z) const
{
    if (X < 0 || Y < 0 || Z < 0 || X >= this->get_Lx() || Y >= this->get_Ly() || Z >= this->get_Lz())
    {
        LOGINFO("The site is out of the lattice bounds.", LOG_TYPES::ERROR, 3);
        return {};
    }

    if (this->dim < 2)
    {
        LOGINFO("The dimension is too low for the hexagonal lattice.", LOG_TYPES::ERROR, 3);
        return {};
    }

    static constexpr int _slots[5] = { 0, 2, 1, 0, 2 };

    const int _cell = X + this->get_Lx() * (Y + this->get_Ly() * Z);
    v_1d<uint> _ring = { uint(_cell * int(this->get_SitesPerCell()) + 1) };
    for (const int _slot : _slots)
    {
        const int _nei = this->nn[_ring.back()][_slot];
        if(this->wrong_nei(_nei))
        {
            return {};
        }
        _ring.push_back(uint(_nei));
    }

    // the sixth bond must close the ring, and all six sites must differ
    if(this->nn[_ring.back()][1] != int(_ring.front()))
    {
        return {};
    }
    auto _sorted = _ring;
    std::sort(_sorted.begin(), _sorted.end());
    if(std::adjacent_find(_sorted.begin(), _sorted.end()) != _sorted.end())
    {
        return {};
    }
    return _ring;
}

// ####################################################################################################

/*
* @brief Returns the real space difference between lattice site cooridinates given in ascending order.
* From left to right. Then second row left to right etc.
* @param i First coordinate
* @param j Second coordinate
* @return Three-dimensional tuple (vector of vec[i]-vec[j])
*/
t_3d<int> Lattice::getSiteDifference(t_3d<int> i, uint j) const
{
    const auto& [x1, y1, z1] = i;
    const int z = z1 - this->get_coordinates(j, Z);
    const int y = y1 - this->get_coordinates(j, Y);
    const int x = x1 - this->get_coordinates(j, X);
    // returns the site difference
    return std::tuple<int, int, int>(x, y, z);
}

// ####################################################################################################

/*
* @brief Returns the real space difference between lattice site cooridinates given in ascending order.
* From left to right. Then second row left to right etc.
* @param i First coordinate
* @param j Second coordinate
* @return Three-dimensional tuple (vector of vec[i]-vec[j])
*/
t_3d<int> Lattice::getSiteDifference(uint i, uint j) const
{
    const int z = this->get_coordinates(i, Z) - this->get_coordinates(j, Z);
    const int y = this->get_coordinates(i, Y) - this->get_coordinates(j, Y);
    const int x = this->get_coordinates(i, X) - this->get_coordinates(j, X);
    // returns the site difference
    return std::tuple<int, int, int>(x, y, z);
}

// ####################################################################################################

/*
* @brief Calculates the distance norm between two lattice site vectors.
* @param i First coordinate
* @param j Second coordinate
* @return magnitude of the distance vector
*/
double Lattice::getSiteDistance(uint i, uint j) const
{
    auto [x, y, z] = this->getSiteDifference(i, j);
    auto r          = this->getRealVec(x, y, z);
    return std::sqrt(arma::dot(r, r));
}

// ####################################################################################################

/*
* @brief Calculates the DFT matrix for the lattice
* @param phase If true, the phase is included in the calculation
* @note The DFT matrix is calculated only once
* @note Can be faster with using FFT -> to think about
* @url https://en.wikipedia.org/wiki/DFT_matrix
*/
void Lattice::calculate_dft_matrix(bool phase)
{
    this->dft_  = arma::Mat<cpx>(this->Ns, this->Ns, arma::fill::zeros);
    cpx omega_x = std::exp(-I * cpx(TWOPI / this->get_Lx()));
    cpx omega_y = std::exp(-I * cpx(TWOPI / this->get_Ly()));
    cpx omega_z = std::exp(-I * cpx(TWOPI / this->get_Lz()));

    cpx e_min_pi = std::exp(-I * cpx(PI));
    // do double loop - not perfect solution

    // rvectors
    for (int row = 0; row < this->Ns; ++row)
    {
        const auto x_row        = this->get_coordinates(row, direction::X);
        const auto y_row        = this->get_coordinates(row, direction::Y);
        const auto z_row        = this->get_coordinates(row, direction::Z);
        // kvectors
        for (int col = 0; col < this->Ns; ++col)
        {
            const auto x_col    = this->get_coordinates(col, direction::X);
            const auto y_col    = this->get_coordinates(col, direction::Y);
            const auto z_col    = this->get_coordinates(col, direction::Z);

            // to shift by -PI
            cpx phase_x         = phase ? ((x_col % 2) != 0 ? e_min_pi : 1.0) : 1.0;
            cpx phase_y         = phase ? ((y_col % 2) != 0 ? e_min_pi : 1.0) : 1.0;
            cpx phase_z         = phase ? ((z_col % 2) != 0 ? e_min_pi : 1.0) : 1.0;
            // set the omegas - not optimal powers, but is calculated once
            this->dft_(row, col) = std::pow(omega_x, x_row * x_col) * std::pow(omega_y, y_row * y_col) * std::pow(omega_z, z_row * z_col) * phase_x * phase_y * phase_z;
        }
    }
    this->dft_ = this->dft_.t();
}

// ####################################################################################################

arma::Mat<cpx> Lattice::calculate_dft_vectors(bool phase)
{
    const uint k_num    = this->get_Ns();
    arma::Mat<cpx> _vc(this->Ns, this->Ns, arma::fill::zeros);

    cpx e_min_pi        = std::exp(-I * cpx(PI));

    // calculate the DFT matrix
    for (int k = 0; k < k_num; k++)
    {
        const auto _k = this->get_kVec(k);

        for (int r = 0; r < k_num; r++)
        {
            const auto _r   = this->get_rVec(r);
            // rows are exponents for given k!
            _vc(k, r)       = (phase ? e_min_pi : 1.0) * std::exp(-I * arma::dot(_k, _r));
        }
    }
    return _vc;
}

// ####################################################################################################

bool Lattice::save_bonds(std::shared_ptr<Lattice> _lat, const std::string &_dir, const std::string& _name)
{
    if (_lat && _lat->type_ == LatticeTypes::HON)
    {
        const auto Ns = _lat->get_Ns();

        arma::Mat<double> bonds_ = -arma::Mat<double>(Ns, 3, arma::fill::ones);
        for (int i = 0; i < Ns; ++i)
        {
            uint NUM_OF_NN = (uint)_lat->get_nn_ForwardNum(i);
            for (uint nn = 0; nn < NUM_OF_NN; nn++)
            {
                if(int nei = _lat->get_nnf(i, nn); nei >= 0)
                {
                    bonds_(i, nn) = nei;
                }
            }
        }
        // save the results to HDF5 file
        saveAlgebraic(_dir, _name, bonds_, "lattice", false);
        return true;
    }
    return false;
}

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
