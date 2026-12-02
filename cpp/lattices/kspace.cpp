/******************************************************************************
 *
 *  @file cpp/lattices/kspace.cpp
 *  @brief Implementations of wave-vector grids and Brillouin-zone paths.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *
 *  @copyright   (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/
#include "../../src/lattices/kspace.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>

namespace lattices::kspace
{
    namespace
    {
        HighSymmetryPoint gamma_point()     { return { "Gamma", { 0.0, 0.0, 0.0 }, "$\\Gamma$", "BZ center" }; }

        // canonical point name of a user label, see bz_path_from_labels
        std::string canonical_label(std::string name)
        {
            const auto first = name.find_first_not_of(" \t");
            const auto last  = name.find_last_not_of(" \t");
            name = first == std::string::npos ? std::string() : name.substr(first, last - first + 1);
            std::transform(name.begin(), name.end(), name.begin(), [](unsigned char ch) { return std::tolower(ch); });
            if(name == "g" || name == "gamma" || name == "\\gamma")
            {
                return "gamma";
            }
            if(!name.empty() && name.back() == '\'')
            {
                name.back() = 'p';
            }
            return name;
        }

        std::string lower_case(std::string name)
        {
            std::transform(name.begin(), name.end(), name.begin(), [](unsigned char ch) { return std::tolower(ch); });
            return name;
        }
    }

    // ################################ HIGH-SYMMETRY POINTS ################################

    std::vector<HighSymmetryPoint> high_symmetry_points(const Lattice& lat)
    {
        switch (lat.get_Type())
        {
        case LatticeTypes::SQ:
            if(lat.get_Dim() == 1)
            {
                return {
                    { "Gamma",  { 0.0, 0.0, 0.0 }, "$0$",       "1D BZ center" },
                    { "X",      { 0.5, 0.0, 0.0 }, "$\\pi$",    "Zone boundary" },
                    { "Gamma2", { 1.0, 0.0, 0.0 }, "$2\\pi$",   "Wrapped Gamma" } };
            }
            if(lat.get_Dim() == 2)
            {
                return {
                    gamma_point(),
                    { "X",      { 0.5, 0.0, 0.0 }, "$X$",       "Zone face center" },
                    { "M",      { 0.5, 0.5, 0.0 }, "$M$",       "Zone corner" },
                    { "Y",      { 0.0, 0.5, 0.0 }, "$Y$",       "Zone face center (y)" } };
            }
            return {
                gamma_point(),
                { "X",          { 0.5, 0.0, 0.0 }, "$X$",       "Face center" },
                { "M",          { 0.5, 0.5, 0.0 }, "$M$",       "Edge center" },
                { "R",          { 0.5, 0.5, 0.5 }, "$R$",       "Corner" } };
        case LatticeTypes::TRI:
        case LatticeTypes::HON:
            return {
                gamma_point(),
                { "M",          { 0.5, 0.0, 0.0 },         "$M$",   "Edge midpoint" },
                { "K",          { 2.0 / 3.0, 1.0 / 3.0, 0.0 }, "$K$",   "Zone corner (Dirac point)" },
                { "Kp",         { 1.0 / 3.0, 2.0 / 3.0, 0.0 }, "$K'$",  "Other zone corner" } };
        default:
            throw std::invalid_argument("No high-symmetry points are defined for this lattice type.");
        }
    }

    // ####################################################################################

    std::vector<HighSymmetryPoint> default_bz_path(const Lattice& lat)
    {
        std::vector<std::string> labels;
        switch (lat.get_Type())
        {
        case LatticeTypes::SQ:
            if(lat.get_Dim() == 1)
            {
                labels = { "Gamma", "X", "Gamma2" };
            }
            else if(lat.get_Dim() == 2)
            {
                labels = { "Gamma", "X", "M", "Gamma" };
            }
            else
            {
                labels = { "Gamma", "X", "M", "Gamma", "R", "X" };
            }
            break;
        case LatticeTypes::TRI:
            labels = { "Gamma", "M", "K", "Gamma" };
            break;
        case LatticeTypes::HON:
            labels = { "Gamma", "K", "M", "Gamma" };
            break;
        default:
            throw std::invalid_argument("No default path is defined for this lattice type.");
        }
        return bz_path_from_labels(lat, labels);
    }

    // ####################################################################################

    std::vector<HighSymmetryPoint> bz_path_from_labels(const Lattice& lat, const std::vector<std::string>& labels)
    {
        const auto points = high_symmetry_points(lat);
        std::vector<HighSymmetryPoint> path;
        path.reserve(labels.size());
        for (const auto& name : labels)
        {
            const auto wanted = canonical_label(name);
            const auto found  = std::find_if(points.begin(), points.end(),
                [&](const HighSymmetryPoint& p) { return lower_case(p.label) == wanted; });
            if(found == points.end())
            {
                throw std::invalid_argument("Unknown high-symmetry point: " + name);
            }
            path.push_back(*found);
        }
        return path;
    }

    // ################################### BZ PATH ########################################

    BzPath brillouin_zone_path(const Lattice& lat, const std::vector<HighSymmetryPoint>& path, std::size_t points_per_segment)
    {
        if(path.size() < 2)
        {
            throw std::invalid_argument("A Brillouin-zone path needs at least two points.");
        }
        if(points_per_segment == 0)
        {
            throw std::invalid_argument("A path segment needs at least one point.");
        }

        const arma::mat B   = lat.reciprocal_vectors();
        const std::size_t n = points_per_segment * (path.size() - 1);

        BzPath out;
        out.k       = arma::mat(n, 3);
        out.frac    = arma::mat(n, 3);
        out.dist    = arma::vec(n, arma::fill::zeros);
        out.labels.push_back({ 0, path.front().latex_label });

        std::size_t row = 0;
        for (std::size_t seg = 0; seg + 1 < path.size(); ++seg)
        {
            const arma::vec f0 = { path[seg].frac[0], path[seg].frac[1], path[seg].frac[2] };
            const arma::vec f1 = { path[seg + 1].frac[0], path[seg + 1].frac[1], path[seg + 1].frac[2] };
            for (std::size_t j = 0; j < points_per_segment; ++j, ++row)
            {
                const arma::vec f = f0 + (f1 - f0) * (double(j) / double(points_per_segment));
                out.frac.row(row) = f.t();
                out.k.row(row)    = (B * f).t();
                if(row > 0)
                {
                    out.dist(row) = out.dist(row - 1) + arma::norm(out.k.row(row) - out.k.row(row - 1));
                }
            }
            out.labels.push_back({ row, path[seg + 1].latex_label });
        }
        return out;
    }

    // #################################### K GRID ########################################

    arma::mat k_grid(const Lattice& lat, const std::array<std::size_t, 3>& n, const std::array<double, 3>& flux)
    {
        if(n[0] == 0 || n[1] == 0 || n[2] == 0)
        {
            throw std::invalid_argument("A k grid needs at least one point per axis.");
        }

        const arma::mat B       = lat.reciprocal_vectors();
        const double two_pi     = static_cast<double>(TWOPI);
        arma::mat k(n[0] * n[1] * n[2], 3);

        std::size_t row = 0;
        for (std::size_t ix = 0; ix < n[0]; ++ix)
        {
            for (std::size_t iy = 0; iy < n[1]; ++iy)
            {
                for (std::size_t iz = 0; iz < n[2]; ++iz, ++row)
                {
                    const arma::vec f = {
                        (double(ix) + flux[0] / two_pi) / double(n[0]),
                        (double(iy) + flux[1] / two_pi) / double(n[1]),
                        (double(iz) + flux[2] / two_pi) / double(n[2]) };
                    k.row(row) = (B * f).t();
                }
            }
        }
        return k;
    }
}

// --------------------------------------------------------------------------
//! EOF
// --------------------------------------------------------------------------
