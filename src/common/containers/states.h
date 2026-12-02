/******************************************************************************
 *
 *  @file src/common/containers/states.h
 *  @brief Transformation of orbital index lists to Fock-basis state vectors and bitsets.
 *
 *  @project general_cpp
 *  @author  Maksymilian Kliczkowski
 *  @details Needs the Armadillo backend.
 *
 *  @copyright (c) 2024-2026 Maksymilian Kliczkowski
 *  SPDX-License-Identifier: MIT
 *
 ******************************************************************************/

#pragma once
#ifndef CONTAINERS_STATES_H
#define CONTAINERS_STATES_H

#include "../../algebra/backend_config.h"
#include "../../third_party/dynamic_bitset.hpp"

// -----------------------------------------------------------------------------

/*
* @brief Namespace that provides methods for manipulating with states.
* States are represented with Armadillo columns of doubles.
*/
namespace States
{
    // ###################### T R A N S F O R M A T I O N ######################

    /*
    * @brief Transform vector of indices to full state in Fock real space basis.
    * @param _Ns number of lattice sites
    * @param _state single particle orbital indices
    * @returns an Armadillo vector in the Fock basis
    */
    template<typename _T>
    inline arma::Col<double> transformIdxToState(uint _Ns, const _T& _state)
    {
        arma::Col<double> _out(_Ns, arma::fill::zeros);
        for (auto& i : _state)
            _out(i) = 1;
        return _out;
    }

    template <typename _T>
    inline arma::Row<double> transformIdxToStateR(uint _Ns, const _T& _state)
    {
        arma::Row<double> _out(_Ns, arma::fill::zeros);
        for (auto& i : _state)
            _out(i) = 1;
        return _out;
    }

    //template<typename _T>
    //inline void transformIdxToState(uint _Ns, const _T& _state, arma::Col<double>& _out)
    //{
    //  _out = arma::Col<double>(_Ns, arma::fill::zeros);
    //  for (auto& i : _state)
    //      _out(i) = 1;
    //}

    // --------------------------------------------------------------------------

    /*
    * @brief Transform vector of indices to full state in Fock real space basis.
    * @param _Ns number of lattice sites
    * @param _state single particle orbital indices
    * @returns an Armadillo vector in the Fock basis
    */
    template<typename _T>
    inline sul::dynamic_bitset<> transformIdxToBitset(uint _Ns, const _T& _state)
    {
        sul::dynamic_bitset<> _out(_Ns);
        for (auto& i : _state)
            _out[_Ns - i - 1] = true;
        return _out;
    }

    //template<typename _T>
    //inline void transformIdxToBitset(uint _Ns, const _T& _state, sul::dynamic_bitset<>& _out)
    //{
    //  _out = sul::dynamic_bitset<>(_Ns);
    //  for (auto& i : _state)
    //      _out[_Ns - i - 1] = true;
    //  return _out;
    //}

    // --------------------------------------------------------------------------

};

#endif // !CONTAINERS_STATES_H
