/******************************************************************************
 *
 *  @file src/lattices/lattices.h
 *  @brief Pure virtual base class for all lattice geometries.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once

#include "../common.h"
#include "../algebra/backend_config.h"
#include "lattice_symmetry.h"
#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

/**
 * @brief One forward bond of a lattice.
 * @details type is the neighbor slot of the bond in the forward table nnF.
 */
struct LatticeBond
{
    uint from;
    uint to;
    int type;
};

// %%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%#
//%
enum LatticeTypes { SQ, HEX, HON, TRI };
                                                        //%
BEGIN_ENUM(LatticeTypes)                                //%
{                                                       //%
    DECL_ENUM_ELEMENT(SQ),                              //%
    DECL_ENUM_ELEMENT(HEX),                             //%
    DECL_ENUM_ELEMENT(HON),                             //%
    DECL_ENUM_ELEMENT(TRI)                              //%
}                                                       //%
END_ENUM(LatticeTypes);                                 //%
//%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
enum BoundaryConditions {   PBC = 0, OBC = 1,           //%
                            MBC = 2, SBC = 3 };         //%
BEGIN_ENUM(BoundaryConditions)                          //%
{                                                       //%
    DECL_ENUM_ELEMENT(PBC),                             //%
    DECL_ENUM_ELEMENT(OBC),                             //%
    DECL_ENUM_ELEMENT(MBC),                             //%
    DECL_ENUM_ELEMENT(SBC)                              //%
}                                                       //%
END_ENUM(BoundaryConditions);                           //%
//%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

/**
 * @brief Base class of all lattice geometries.
 *
 * @details Conventions shared by every geometry.
 * - Site order: site = cell * sites_per_cell + sublattice, with the cell index
 *   cell = x + Lx * (y + Ly * z), so x is the fastest cell coordinate.
 * - Sublattice index: site % sites_per_cell (0 = A, 1 = B for two-site cells).
 * - Lengths: real-space vectors are in units of the lattice constant a (set per
 *   geometry), primitive vectors are a1, a2, a3 in Cartesian components.
 * - Reciprocal vectors: b_i with a_i . b_j = 2 pi delta_ij, as columns of
 *   reciprocal_vectors(). Wave vectors are k = f1 b1 + f2 b2 + f3 b3.
 * - Neighbor tables: nn[site][slot] holds the neighbor site, or -1 when an open
 *   boundary removes it. The forward table nnF keeps each bond once. The slot
 *   meaning is fixed per geometry: square {+x, +y, +z, -x, -y, -z} (2D: {+x, +y,
 *   -x, -y}), triangular {+a1, -a1, +a2, -a2, +(a1-a2), -(a1-a2)}, honeycomb
 *   {0: z-type, 1: y-type, 2: x-type} as in the Kitaev model.
 * - Boundary conditions: PBC wraps x, y and z. MBC wraps x only. SBC wraps y
 *   only. OBC wraps nothing.
 * - Boundary flux phases are in radians. A bond that wraps forward along an axis
 *   carries the phase exp(i flux_axis).
 */
class Lattice
{
protected:
    BoundaryConditions _BC  = BoundaryConditions::PBC;
    LatticeTypes type_      = LatticeTypes::SQ;
    std::string type        = "";

    unsigned int dim        = 1;
    unsigned int Ns         = 1;

    v_2d<int> nn;
    v_2d<int> nnF;
    v_1d<uint> nnForward;

    v_2d<int> nnn;
    v_2d<int> nnnF;
    v_1d<uint> nnnForward;

    v_2d<int> coord;
    v_3d<int> spatialNorm;

    arma::vec      a1;
    arma::vec      a2;
    arma::vec      a3;
    arma::vec      b1;
    arma::vec      b2;
    arma::vec      b3;
    arma::mat kVec;
    arma::mat rVec;
    arma::Mat<cpx> dft_;

public:
    enum direction { X, Y, Z };

    virtual ~Lattice()
    {
        LOGINFOG("General lattice is destroyed.", LOG_TYPES::DEBUG, 3);
    };

    //! Number of unit cells along x.
    [[nodiscard]] virtual int get_Lx() const = 0;
    //! Number of unit cells along y.
    [[nodiscard]] virtual int get_Ly() const = 0;
    //! Number of unit cells along z.
    [[nodiscard]] virtual int get_Lz() const = 0;

    /**
     * @brief Raw difference of the stored cell coordinates, coord(i) - coord(j).
     * @details No periodic wrapping is applied. Use minimum_image_displacement
     * for the shortest displacement on a torus.
     */
    [[nodiscard]] auto getSiteDifference(t_3d<int> i, uint j) const -> t_3d<int>;
    //! Raw difference of the stored cell coordinates, coord(i) - coord(j), without wrapping.
    [[nodiscard]] auto getSiteDifference(uint i, uint j) const -> t_3d<int>;
    //! Length of getRealVec applied to the raw coordinate difference of two sites, without wrapping.
    [[nodiscard]] auto getSiteDistance(uint i, uint j) const -> double;

    /**
     * @brief Shortest Euclidean image of a Cartesian vector under the periodic boundaries.
     * @details Searches integer shifts of the periodic supercell vectors Lx a1,
     * Ly a2, Lz a3, restricted to the axes below the lattice dimension that are
     * periodic for the boundary condition. Follows the method
     * minimum_image_displacements of the Python package general_lattice. Skew
     * cells are handled by a bounded search around the rounded fractional shift.
     * @param _d Cartesian vector, three components.
     * @returns The image of _d with the smallest norm. _d itself if no axis is periodic.
     */
    [[nodiscard]] arma::vec minimum_image(const arma::vec& _d) const;

    /**
     * @brief Minimum-image displacement from site i to site j, r_j - r_i.
     * @details Uses site_position, so the sublattice offset is included. Follows
     * the method displacement of the Python package general_lattice.
     */
    [[nodiscard]] arma::vec minimum_image_displacement(uint i, uint j) const;

    //! Norm of minimum_image_displacement(i, j). Follows the method distance of general_lattice.
    [[nodiscard]] double minimum_image_distance(uint i, uint j) const;

    /**
     * @brief Cartesian position of a site: its cell origin plus the sublattice offset.
     * @details The cell origin is getRealVec of the cell coordinates. Not defined
     * for the hexagonal brick-wall layout, which throws.
     */
    [[nodiscard]] virtual arma::vec site_position(uint site) const;

    //! Cartesian offset of the sublattice sub inside a unit cell, in units of a. Zero for one-site cells.
    [[nodiscard]] virtual arma::vec get_basis_vector(uint sub) const { return arma::vec(3, arma::fill::zeros); };

    //! Primitive vectors a1, a2, a3 as the columns of a 3 x 3 matrix.
    [[nodiscard]] arma::mat primitive_vectors() const;

    //! Reciprocal vectors b1, b2, b3 as columns of a 3 x 3 matrix, with a_i . b_j = 2 pi delta_ij.
    [[nodiscard]] arma::mat reciprocal_vectors() const;

    /**
     * @brief Cell coordinates (x, y, z) of the cell that holds a site.
     * @details Site order is site = cell * sites_per_cell + sublattice. This is
     * not the stored coordinate coord, which counts half cells along y for the
     * honeycomb.
     */
    [[nodiscard]] std::array<int, 3> cell_coordinates(uint site) const;

    [[nodiscard]] virtual arma::vec getRealVec(int x, int y, int z) const = 0;
    [[nodiscard]] virtual int getNorm(int x, int y, int z) const = 0;

    [[nodiscard]] virtual uint get_nn_ForwardNum(int site, int num) const = 0;
    [[nodiscard]] virtual uint get_nnn_ForwardNum(int site, int num) const = 0;
    [[nodiscard]] virtual v_1d<uint> get_nn_ForwardNum(int, v_1d<uint>) const = 0;
    [[nodiscard]] virtual v_1d<uint> get_nnn_ForwardNum(int, v_1d<uint>) const = 0;
    //! Neighbor of a site along a Cartesian direction. The slot is geometry specific.
    [[nodiscard]] virtual int get_nn(int site, direction d) const = 0;
    //! Forward neighbor in slot n of the forward table, or -1 if the slot holds no bond.
    [[nodiscard]] virtual int get_nnf(int site, int n) const { return this->nnF[site][n]; };

    [[nodiscard]] auto get_nn_ForwardNum(int site) const -> uint { return (uint)this->nnForward.size(); };
    [[nodiscard]] auto get_nnn_ForwardNum(int site) const -> uint { return (uint)this->nnnForward.size(); };
    [[nodiscard]] auto get_nn(int site, int nei_num) const -> int { return this->nn[site][nei_num]; };
    [[nodiscard]] auto get_nnn(int site, int nei_num) const -> int { return this->nnn[site][nei_num]; };
    [[nodiscard]] auto get_nn(int site) const -> uint { return (uint)this->nn[site].size(); };
    [[nodiscard]] auto get_nnn(int site) const -> uint { return (uint)this->nnn[site].size(); };
    [[nodiscard]] auto get_nei(int lat_site, int corr_len) const -> int;

    // ----------------------- LATTICE GRAPH / BONDS
    //! Sublattice index of a site, site % sites_per_cell.
    [[nodiscard]] virtual uint get_Sublattice(uint site) const { return 0; };

    /**
     * @brief All forward bonds, in site order and then slot order.
     * @details The slot of the forward table becomes the bond type.
     */
    [[nodiscard]] v_1d<LatticeBond> get_bonds() const;
    //! Number of valid nearest neighbors of a site.
    [[nodiscard]] uint coordination_number(int _site) const;
    //! Symmetric nearest-neighbor adjacency matrix, 1 for neighbors and 0 otherwise.
    [[nodiscard]] arma::SpMat<double> adjacency_matrix() const;
    //! Sublattice index of every site.
    [[nodiscard]] v_1d<uint> sublattice_partition() const;

    /**
     * @brief Cell winding of the bond from site i to site j.
     * @details Component a is +1 when the bond wraps forward along axis a (the
     * last cell layer to the first), -1 when it wraps backward, and 0 otherwise.
     * Only periodic axes wrap. The winding is read from the cell coordinates, so
     * it is exact for extents of at least three cells along a periodic axis. For
     * two cells the two bonds are parallel and no winding is assigned. Follows
     * the method bond_winding of the Python package general_lattice.
     * @throws std::out_of_range if a site is outside the lattice.
     * @throws std::invalid_argument if the sites are not nearest neighbors.
     */
    [[nodiscard]] std::array<int, 3> bond_winding(uint i, uint j) const;

    //! Cell winding of every forward bond, in the order of get_bonds().
    [[nodiscard]] v_1d<std::array<int, 3>> bond_windings() const;

    /**
     * @brief Boundary phase of every forward bond, exp(i w . flux).
     * @details One entry per bond of get_bonds(). w is the bond winding and flux
     * = (flux_x, flux_y, flux_z) is in radians. Bonds that do not wrap carry 1.
     * Follows the method boundary_phase of the Python package general_lattice.
     */
    [[nodiscard]] arma::cx_vec boundary_flux_phases(double _flux_x, double _flux_y, double _flux_z) const;

    /**
     * @brief Nearest-neighbor hopping matrix with boundary flux phases.
     * @details Entry (i, j) is exp(i w_ij . flux) for every neighbor pair, with
     * w_ij the winding of the bond from i to j. The matrix is Hermitian, the
     * diagonal is zero and all hopping amplitudes are 1. Follows the method
     * hopping_matrix_with_flux of the Python package general_lattice, without
     * next-nearest hoppings.
     * @param _flux_x Flux along x, radians.
     * @param _flux_y Flux along y, radians.
     * @param _flux_z Flux along z, radians.
     */
    [[nodiscard]] arma::cx_mat hopping_matrix_with_flux(double _flux_x, double _flux_y, double _flux_z) const;

    //! Number of sites in one unit cell.
    [[nodiscard]] virtual uint get_SitesPerCell() const = 0;
    [[nodiscard]] uint get_Cells() const { return this->Ns / this->get_SitesPerCell(); }

    [[nodiscard]] bool is_periodic_x() const { return this->_BC == BoundaryConditions::PBC || this->_BC == BoundaryConditions::MBC; }
    [[nodiscard]] bool is_periodic_y() const { return this->_BC == BoundaryConditions::PBC || this->_BC == BoundaryConditions::SBC; }
    [[nodiscard]] bool is_periodic_z() const { return this->_BC == BoundaryConditions::PBC; }

    //! Pure translations of the 2D torus, see LatticeSym::translation_perms.
    [[nodiscard]] std::vector<std::vector<uint32_t>> get_translation_perms() const
    {
        return LatticeSym::translation_perms(
            static_cast<std::size_t>(this->get_Lx()),
            static_cast<std::size_t>(this->get_Ly()),
            static_cast<std::size_t>(this->get_SitesPerCell())
        );
    }

    /**
     * @brief Unit-cell translation along an axis with the boundary phase.
     * @param axis Translation axis (0 = x, 1 = y, 2 = z). It must be periodic.
     * @param flux Boundary flux along the axis, radians.
     * @throws std::invalid_argument if the axis is not periodic.
     */
    [[nodiscard]] LatticeSym::PhasedTranslation get_phased_translation(std::size_t axis, double flux) const;

    [[nodiscard]] const arma::Mat<cpx>& get_DFT() const { return this->dft_; };
    [[nodiscard]] LatticeTypes get_Type() const { return this->type_; };
    [[nodiscard]] std::string get_type() const { return this->type; };

    /**
     * @brief Allowed wave vectors of the finite lattice, one row per cell.
     * @details Cartesian components, row index q = qx + Lx (qy + Ly qz). The
     * square and honeycomb grids start at -pi per axis (f = -1/2 + q / L in
     * reciprocal units). The triangular grid starts at the Gamma point
     * (f = q / L). See lattices::kspace::k_grid for a grid that always starts at Gamma.
     */
    [[nodiscard]] arma::mat get_kVec() const { return this->kVec; };
    [[nodiscard]] arma::subview_row<double> get_kVec(uint row) { return this->kVec.row(row); };

    //! Cartesian cell origins, one row per cell, in the cell order of the sites.
    [[nodiscard]] arma::mat get_rVec() const { return this->rVec; };
    [[nodiscard]] arma::subview_row<double> get_rVec(uint row) { return this->rVec.row(row); };

    [[nodiscard]] v_3d<int> get_spatial_norm() const { return this->spatialNorm; };
    [[nodiscard]] auto get_spatial_norm(int x, int y, int z) const -> int { return this->spatialNorm[x][y][z]; };
    //! Stored coordinate of a site along an axis. For the honeycomb the y value counts half cells.
    [[nodiscard]] auto get_coordinates(int site, direction axis) const -> int { return this->coord[site][axis]; };
    [[nodiscard]] auto get_Ns() const -> uint { return this->Ns; };
    [[nodiscard]] bool wrong_nei(std::ptrdiff_t nei) const noexcept
    {
        return nei < 0 || static_cast<std::size_t>(nei) >= static_cast<std::size_t>(this->Ns);
    }
    [[nodiscard]] auto get_Dim() const -> uint { return this->dim; };
    [[nodiscard]] auto get_info() const -> std::string;

    void calculate_nn();
    void calculate_nnn();
    void calculate_spatial_norm();

    virtual void calculate_nn(bool pbcx, bool pbcy, bool pbcz)
    {
    };
    virtual void calculate_nnn(bool pbcx, bool pbcy, bool pbcz)
    {
    };

    virtual void calculate_nn_pbc()
    {
        this->calculate_nn(true, true, true);
    };
    virtual void calculate_nn_obc()
    {
        this->calculate_nn(false, false, false);
    };
    virtual void calculate_nn_mbc()
    {
        this->calculate_nn(true, false, false);
    };
    virtual void calculate_nn_sbc()
    {
        this->calculate_nn(false, true, false);
    };

    virtual void calculate_nnn_pbc()
    {
        this->calculate_nnn(true, true, true);
    };
    virtual void calculate_nnn_obc()
    {
        this->calculate_nnn(false, false, false);
    };

    virtual void calculate_coordinates() = 0;

    virtual void calculate_dft_matrix(bool phase = true);
    virtual arma::Mat<cpx> calculate_dft_vectors(bool phase = true);

    virtual t_3d<int> getNumElems() = 0;
    virtual t_3d<int> get_sym_pos_inv(int x, int y, int z) = 0;
    virtual t_3d<int> get_sym_pos(int x, int y, int z) = 0;
    virtual bool symmetry_checker(int xx, int yy, int zz) = 0;

private:
    virtual void calculate_kVec() = 0;
    virtual void calculate_rVec() = 0;

public:
    /**
     * @brief Sites of the hexagonal plaquette that belongs to the cell (X, Y, Z).
     * @details Empty for geometries without hexagonal plaquettes. Where defined,
     * the six sites are in ring order, starting at the B site of the cell.
     */
    [[nodiscard]] virtual v_1d<uint> get_flux_sites(int X, int Y, int Z = 0) const { return {}; };

    static bool save_bonds(std::shared_ptr<Lattice> _lat, const std::string& _dir, const std::string& _name = "history.h5");

protected:
    /**
     * @brief Hexagon of a three-slot colored lattice that starts at the B site of a cell.
     * @details Walks the neighbor slots 0, 2, 1, 0, 2 from the B site, which gives
     * the six sites in ring order, and then checks that slot 1 closes the ring.
     * @returns The six sites, or an empty list if the cell is outside the lattice,
     * the lattice is one-dimensional, a bond is missing (open boundary) or the
     * ring does not close (extent too small).
     */
    [[nodiscard]] v_1d<uint> hexagon_from_cell(int X, int Y, int Z) const;
};

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
