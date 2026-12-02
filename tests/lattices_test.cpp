/******************************************************************************
 *
 *  @file tests/lattices_test.cpp
 *  @brief Checks lattice geometry, boundary flux, k space and site selections.
 *
 *  The reference values follow from the lattice vectors by hand:
 *  minimum-image distances, phased translations, bond windings and flux phases,
 *  honeycomb plaquettes, high-symmetry points, k grids, Brillouin-zone paths, graph shells.
 *  Returns 0 if every check passes, 1 otherwise.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#include "lattices/honeycomb.h"
#include "lattices/hexagonal.h"
#include "lattices/kspace.h"
#include "lattices/lattice_symmetry.h"
#include "lattices/regions.h"
#include "lattices/square.h"
#include "lattices/triangular.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
    constexpr double TOLERANCE  = 1e-12;
    constexpr double PI_VALUE   = 3.14159265358979323846;

    int failures = 0;

    void check(bool ok, const std::string& what)
    {
        std::cout << what << (ok ? ": ok" : ": FAILED") << std::endl;
        if(!ok)
        {
            ++failures;
        }
    }

    bool near(double a, double b)
    {
        return std::abs(a - b) < TOLERANCE;
    }

    bool near_vec(const arma::vec& v, double x, double y, double z)
    {
        return near(v(0), x) && near(v(1), y) && near(v(2), z);
    }

    template <typename _F>
    bool throws(_F&& f)
    {
        try
        {
            f();
        }
        catch (const std::exception&)
        {
            return true;
        }
        return false;
    }

    // true if consecutive ring sites are nearest neighbors, including the closing pair
    bool is_ring(const Lattice& lat, const std::vector<uint>& ring)
    {
        for (std::size_t k = 0; k < ring.size(); ++k)
        {
            const uint a = ring[k];
            const uint b = ring[(k + 1) % ring.size()];
            bool bonded = false;
            for(uint slot = 0; slot < lat.get_nn(int(a)); ++slot)
            {
                bonded = bonded || lat.get_nn(int(a), int(slot)) == int(b);
            }
            if(!bonded)
            {
                return false;
            }
        }
        return true;
    }

    // ------------------------------------------------------------------ minimum image

    void test_minimum_image()
    {
        // 4 x 4 square torus, unit lattice constant: site = x + 4 y
        SquareLattice pbc(4, 4, 1, 2, 0);
        const auto raw = pbc.getSiteDifference(uint(3), uint(0));
        check(std::get<0>(raw) == 3 && std::get<1>(raw) == 0, "raw difference (3,0) is kept");
        check(near_vec(pbc.minimum_image_displacement(0, 3), -1.0, 0.0, 0.0), "PBC displacement 0 -> 3 is (-1,0,0)");
        check(near(pbc.minimum_image_distance(0, 15), std::sqrt(2.0)), "PBC distance 0 -> 15 is sqrt(2)");
        check(near(pbc.minimum_image_distance(0, 10), std::sqrt(8.0)), "PBC distance 0 -> 10 is sqrt(8)");

        SquareLattice obc(4, 4, 1, 2, 1);
        check(near_vec(obc.minimum_image_displacement(0, 3), 3.0, 0.0, 0.0), "OBC displacement 0 -> 3 is (3,0,0)");

        SquareLattice mbc(4, 4, 1, 2, 2);
        check(near_vec(mbc.minimum_image_displacement(0, 15), -1.0, 3.0, 0.0), "MBC wraps x only: 0 -> 15 is (-1,3,0)");

        SquareLattice sbc(4, 4, 1, 2, 3);
        check(near_vec(sbc.minimum_image_displacement(0, 15), 3.0, -1.0, 0.0), "SBC wraps y only: 0 -> 15 is (3,-1,0)");

        // skew cell: a1 = (1,0), a2 = (1/2, sqrt(3)/2), 5 x 5 cells
        TriangularLattice tri(5, 5, 0);
        check(near_vec(tri.minimum_image_displacement(0, 4), -1.0, 0.0, 0.0), "triangular 0 -> (4,0) is -a1");
        check(near_vec(tri.minimum_image_displacement(0, 20), -0.5, -std::sqrt(3.0) / 2.0, 0.0), "triangular 0 -> (0,4) is -a2");
        check(near(tri.minimum_image_distance(0, 24), std::sqrt(3.0)), "triangular 0 -> (4,4) is -(a1+a2), length sqrt(3)");

        // honeycomb: every bond has the length of the lattice constant, also across the boundary
        Honeycomb hon(3, 3, 1, 2, 0);
        check(near_vec(hon.minimum_image_displacement(0, 1), 0.0, 1.0, 0.0), "honeycomb A -> B of one cell is (0,1,0)");
        bool unit_bonds = true;
        for(const auto& bond : hon.get_bonds())
        {
            unit_bonds = unit_bonds && near(hon.minimum_image_distance(bond.from, bond.to), 1.0);
        }
        check(unit_bonds, "honeycomb PBC: all 27 bonds have length 1");

        HexagonalLattice hex(4, 4, 1, 2, 0);
        check(throws([&] { (void)hex.minimum_image_displacement(0, 1); }), "hexagonal brick wall has no site positions");
    }

    // ------------------------------------------------------------------ phased translation

    void test_phased_translation()
    {
        // 3 x 2 torus, one site per cell, site = x + 3 y, flux pi/2 along x
        const double flux = PI_VALUE / 2.0;
        const auto t = LatticeSym::phased_translation(3, 2, 1, 1, 0, flux);
        const LatticeSym::Perm expected_perm { 1, 2, 0, 4, 5, 3 };
        check(t.perm == expected_perm, "translation along x permutes {1,2,0,4,5,3}");

        const std::complex<double> wrap(0.0, -1.0);
        bool phases_ok = true;
        for(std::size_t site = 0; site < 6; ++site)
        {
            phases_ok = phases_ok && std::abs(t.phase[site] - ((site % 3 == 2) ? wrap : std::complex<double>(1.0, 0.0))) < TOLERANCE;
        }
        check(phases_ok, "wrap phase exp(-i pi/2) = -i on x = 2, one elsewhere");

        // T^3 = exp(-i flux) on every site
        bool power_ok = true;
        for (std::size_t site = 0; site < 6; ++site)
        {
            std::size_t s = site;
            std::complex<double> phase = 1.0;
            for (int step = 0; step < 3; ++step)
            {
                phase *= t.phase[s];
                s = t.perm[s];
            }
            power_ok = power_ok && s == site && std::abs(phase - wrap) < TOLERANCE;
        }
        check(power_ok, "T^3 = exp(-i flux) on every site");

        SquareLattice obc(3, 2, 1, 2, 1);
        check(throws([&] { (void)obc.get_phased_translation(0, flux); }), "open boundary has no translation");
    }

    // ------------------------------------------------------------------ bond winding and flux

    void test_flux()
    {
        // 3 x 3 square torus, flux (0.7, 0.3) rad
        SquareLattice sq(3, 3, 1, 2, 0);
        check(sq.bond_winding(2, 0) == std::array<int, 3>({ 1, 0, 0 }), "bond (2,0,0) -> (0,0,0) wraps forward in x");
        check(sq.bond_winding(0, 2) == std::array<int, 3>({ -1, 0, 0 }), "bond (0,0,0) -> (2,0,0) wraps backward in x");
        check(sq.bond_winding(6, 0) == std::array<int, 3>({ 0, 1, 0 }), "bond (0,2,0) -> (0,0,0) wraps forward in y");
        check(throws([&] { (void)sq.bond_winding(0, 4); }), "non-neighbors have no winding");

        const auto phases = sq.boundary_flux_phases(0.7, 0.3, 0.0);
        const auto bonds = sq.get_bonds();
        bool phases_ok = phases.n_elem == bonds.size() && bonds.size() == 18;
        std::size_t wrapped = 0;
        for (std::size_t b = 0; b < bonds.size(); ++b)
        {
            const int type = bonds[b].type;
            const bool wraps = (type == 0 && bonds[b].from % 3 == 2) || (type == 1 && bonds[b].from / 3 == 2);
            const double angle = type == 0 ? 0.7 : 0.3;
            const std::complex<double> expected = wraps ? std::exp(std::complex<double>(0.0, angle)) : std::complex<double>(1.0, 0.0);
            phases_ok = phases_ok && std::abs(phases(b) - expected) < TOLERANCE;
            wrapped += wraps ? 1 : 0;
        }
        check(phases_ok && wrapped == 6, "square bond phases: 6 wrapped bonds carry exp(i flux)");

        const auto H = sq.hopping_matrix_with_flux(0.7, 0.3, 0.0);
        check(arma::norm(H - H.t(), "fro") < TOLERANCE, "hopping matrix is Hermitian");
        check(std::abs(H(2, 0) - std::exp(std::complex<double>(0.0, 0.7))) < TOLERANCE, "H(2,0) = exp(0.7 i)");
        check(std::abs(H(0, 2) - std::exp(std::complex<double>(0.0, -0.7))) < TOLERANCE, "H(0,2) = exp(-0.7 i)");
        check(arma::accu(arma::abs(H) > 0.5) == 36, "9 sites x 4 neighbors = 36 hoppings");

        // honeycomb 3 x 3: type 1 (slot 1) crosses x at X = 2, type 0 (slot 0) crosses y at Y = 2, type 2 stays in the cell
        Honeycomb hon(3, 3, 1, 2, 0);
        const auto hphases = hon.boundary_flux_phases(0.4, 1.1, 0.0);
        const auto hbonds = hon.get_bonds();
        bool hon_ok = hbonds.size() == 27;
        for (std::size_t b = 0; b < hbonds.size(); ++b)
        {
            const int cell = int(hbonds[b].from / 2);
            double angle = 0.0;
            if(hbonds[b].type == 1 && cell % 3 == 2)
            {
                angle = 0.4;
            }
            if(hbonds[b].type == 0 && cell / 3 == 2)
            {
                angle = 1.1;
            }
            hon_ok = hon_ok && std::abs(hphases(b) - std::exp(std::complex<double>(0.0, angle))) < TOLERANCE;
        }
        check(hon_ok, "honeycomb bond phases follow the wrapped cell layers");
    }

    // ------------------------------------------------------------------ plaquettes

    void test_plaquettes()
    {
        Honeycomb hon(3, 3, 1, 2, 0);
        const std::vector<uint> hexagon { 1, 6, 7, 8, 3, 2 };
        check(hon.get_flux_sites(0, 0, 0) == hexagon, "hexagon of cell (0,0) is {1,6,7,8,3,2}");

        const auto plaquettes = hon.get_plaquettes();
        std::vector<int> membership(hon.get_Ns(), 0);
        bool rings_ok = plaquettes.size() == 9;
        for (const auto& ring : plaquettes)
        {
            rings_ok = rings_ok && ring.size() == 6 && is_ring(hon, ring) && std::set<uint>(ring.begin(), ring.end()).size() == 6;
            for(const uint site : ring)
            {
                ++membership[site];
            }
        }
        check(rings_ok, "periodic 3 x 3 honeycomb has 9 closed hexagons");
        check(std::all_of(membership.begin(), membership.end(), [](int m) { return m == 3; }), "every site lies on 3 hexagons");
        check(hon.get_plaquettes(true).size() == 4, "open selection keeps the 4 hexagons that do not wrap");

        Honeycomb open(3, 3, 1, 2, 1);
        check(open.get_plaquettes().size() == 4, "open 3 x 3 honeycomb has 4 hexagons");
        check(open.get_flux_sites(2, 2, 0).empty(), "open boundary cuts the hexagon at the last cell");

        HexagonalLattice hex(4, 4, 1, 2, 0);
        const auto ring = hex.get_flux_sites(1, 1);
        check(ring.size() == 6 && is_ring(hex, ring) && std::set<uint>(ring.begin(), ring.end()).size() == 6, "hexagonal brick-wall hexagon is a closed ring");
    }

    // ------------------------------------------------------------------ k space

    void test_kspace()
    {
        using namespace lattices::kspace;

        SquareLattice sq(4, 4, 1, 2, 0);
        const arma::mat B = sq.reciprocal_vectors();
        check(arma::norm(B - 2.0 * PI_VALUE * arma::eye(3, 3), "fro") < TOLERANCE, "square reciprocal vectors are 2 pi I");

        const auto grid = k_grid(sq, { 2, 2, 1 });
        const arma::mat grid_expected = {
            { 0.0, 0.0, 0.0 }, { 0.0, PI_VALUE, 0.0 }, { PI_VALUE, 0.0, 0.0 }, { PI_VALUE, PI_VALUE, 0.0 } };
        check(arma::norm(grid - grid_expected, "fro") < TOLERANCE, "2 x 2 k grid starts at Gamma, z is the fastest axis, then y");

        const auto twisted = k_grid(sq, { 2, 2, 1 }, { PI_VALUE, 0.0, 0.0 });
        check(near(twisted(0, 0), PI_VALUE / 2.0) && near(twisted(2, 0), 1.5 * PI_VALUE), "flux pi shifts kx by pi / 2 for N = 2");

        const auto path = brillouin_zone_path(sq, default_bz_path(sq), 2);
        const arma::mat path_expected = {
            { 0.0, 0.0, 0.0 }, { PI_VALUE / 2.0, 0.0, 0.0 }, { PI_VALUE, 0.0, 0.0 },
            { PI_VALUE, PI_VALUE / 2.0, 0.0 }, { PI_VALUE, PI_VALUE, 0.0 }, { PI_VALUE / 2.0, PI_VALUE / 2.0, 0.0 } };
        check(arma::norm(path.k - path_expected, "fro") < TOLERANCE, "square path Gamma-X-M-Gamma, 2 points per segment");
        check(near(path.dist(3), 1.5 * PI_VALUE) && near(path.dist(5), 2.0 * PI_VALUE + PI_VALUE / std::sqrt(2.0)), "path distances");
        check(path.labels.size() == 4 && path.labels[1].first == 2 && path.labels[3].first == 6 && path.labels[2].second == "$M$", "path labels");

        const auto named = bz_path_from_labels(Honeycomb(3, 3, 1, 2, 0), { "G", "K'" });
        check(named.size() == 2 && named[0].label == "Gamma" && named[1].label == "Kp", "labels G and K' resolve to Gamma and Kp");
        check(throws([&] { (void)bz_path_from_labels(sq, { "Q" }); }), "unknown label is an error");

        // triangular: |K| = 4 pi / 3 and K is equidistant from Gamma and its neighbors
        TriangularLattice tri(6, 6, 0);
        const arma::mat Bt = tri.reciprocal_vectors();
        const arma::vec Kt = Bt * arma::vec({ 2.0 / 3.0, 1.0 / 3.0, 0.0 });
        check(near(arma::norm(Kt), 4.0 * PI_VALUE / 3.0), "triangular |K| = 4 pi / 3");
        check(near(arma::norm(Kt - Bt.col(0)), arma::norm(Kt)) && near(arma::norm(Kt - Bt.col(0) - Bt.col(1)), arma::norm(Kt)), "triangular K is a zone corner");

        // honeycomb: |K| = 4 pi / (3 sqrt(3)); the A-B structure factor f(k) = sum exp(-i k . delta)
        // is 3 at Gamma, 1 in modulus at M and 0 at K and Kp
        Honeycomb hon(3, 3, 1, 2, 0);
        const arma::mat Bh = hon.reciprocal_vectors();
        const arma::mat Ah = hon.primitive_vectors();
        const arma::vec pB = hon.get_basis_vector(1);
        const arma::vec deltas[3] = { pB, pB - Ah.col(0), pB - Ah.col(1) };
        auto structure = [&](const arma::vec& frac)
        {
            const arma::vec k = Bh * frac;
            std::complex<double> f = 0.0;
            for(const auto& d : deltas)
            {
                f += std::exp(std::complex<double>(0.0, -arma::dot(k, d)));
            }
            return std::abs(f);
        };
        check(near(arma::norm(Bh * arma::vec({ 2.0 / 3.0, 1.0 / 3.0, 0.0 })), 4.0 * PI_VALUE / (3.0 * std::sqrt(3.0))), "honeycomb |K| = 4 pi / (3 sqrt(3))");
        check(near(structure({ 0.0, 0.0, 0.0 }), 3.0) && near(structure({ 0.5, 0.0, 0.0 }), 1.0), "honeycomb |f| = 3 at Gamma and 1 at M");
        check(structure({ 2.0 / 3.0, 1.0 / 3.0, 0.0 }) < TOLERANCE && structure({ 1.0 / 3.0, 2.0 / 3.0, 0.0 }) < TOLERANCE, "honeycomb f = 0 at K and Kp");

        check(throws([&] { (void)high_symmetry_points(HexagonalLattice(4, 4, 1, 2, 0)); }), "hexagonal has no point table");
    }

    // ------------------------------------------------------------------ regions

    void test_regions()
    {
        using namespace lattices;

        SquareLattice pbc(4, 4, 1, 2, 0);
        check(regions::graph_shell(pbc, 0, 1) == std::vector<uint>({ 1, 3, 4, 12 }), "shell 1 of site 0 on the 4 x 4 torus");
        check(regions::graph_shell(pbc, 0, 2) == std::vector<uint>({ 2, 5, 7, 8, 13, 15 }), "shell 2 of site 0 on the 4 x 4 torus");
        check(regions::graph_shell(pbc, 0, 5).empty(), "no site at distance 5 on the 4 x 4 torus");
        check(regions::graph_ball(pbc, 0, 1) == std::vector<uint>({ 0, 1, 3, 4, 12 }), "ball of depth 1 around site 0");
        check(regions::disk(pbc, uint(0), 1.0, true) == std::vector<uint>({ 0, 1, 3, 4, 12 }), "periodic disk of radius 1 around site 0");
        check(regions::disk(pbc, uint(0), 1.0, false) == std::vector<uint>({ 0, 1, 4 }), "plain disk of radius 1 around site 0");

        SquareLattice obc(4, 4, 1, 2, 1);
        check(regions::disk(obc, uint(5), 1.0) == std::vector<uint>({ 1, 4, 5, 6, 9 }), "disk of radius 1 around site 5");
        check(regions::graph_shell(obc, 0, 6) == std::vector<uint>({ 15 }), "open 4 x 4: only the far corner is 6 bonds from site 0");

        Honeycomb hon(3, 3, 1, 2, 0);
        const auto even = regions::sublattice(hon, 0);
        check(even.size() == 9 && even.front() == 0 && even.back() == 16, "sublattice A holds the even sites");
        check(regions::graph_ball(hon, 1, 1).size() == 4, "honeycomb ball of depth 1 holds the site and 3 neighbors");
        check(throws([&] { (void)regions::graph_shell(hon, 99, 1); }), "site outside the lattice is an error");
    }
}

int main()
{
    test_minimum_image();
    test_phased_translation();
    test_flux();
    test_plaquettes();
    test_kspace();
    test_regions();
    std::cout << (failures == 0 ? "all lattice checks passed" : "lattice checks FAILED") << std::endl;
    return failures == 0 ? 0 : 1;
}

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
