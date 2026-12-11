/*
 * MRCPP, a numerical library based on multiresolution analysis and
 * the multiwavelet basis which provide low-scaling algorithms as well as
 * rigorous error control in numerical computations.
 * Copyright (C) 2021 Stig Rune Jensen, Jonas Juselius, Luca Frediani and contributors.
 *
 * This file is part of MRCPP.
 *
 * MRCPP is free software: you can redistribute it and/or modify
 * it under the terms of the GNU Lesser General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * MRCPP is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public License
 * along with MRCPP.  If not, see <https://www.gnu.org/licenses/>.
 *
 * For information on the complete list of contributors to MRCPP, see:
 * <https://mrcpp.readthedocs.io/>
 */

#pragma once

#include <array>
#include <vector>

#include "ConvolutionOperator.h"
#include "functions/GaussExp.h"

namespace mrcpp {

/** @brief One separable term of a D-dimensional kernel:
 * coef * F_0(x_0) * F_1(x_1) * ... * F_{D-1}(x_{D-1})
 *
 * @details Each factor F_d is a GaussExp<1>, a sum of 1D Gaussians, which is
 * projected as a single 1D kernel tree (one tree per direction and term).
 */
template <int D> struct SeparableTerm {
    double coef{1.0};
    std::array<GaussExp<1>, D> factors;
};

/// A separable kernel: K(r) = sum_t coef_t prod_d F_{t,d}(r_d)
template <int D> using SeparableKernel = std::vector<SeparableTerm<D>>;

/** @class SeparableConvolution
 *
 * @brief Convolution with a kernel given as a sum of separable terms, with a
 * different 1D factor in each direction.
 *
 * @details For each term the D factors are balanced: factor d is scaled by
 * s_d = G / nu_d with G = (|coef| prod_d nu_d)^{1/D}, where
 * nu_d = sum_k |c_k| sqrt(pi / beta_k) is the L1 norm of a positive Gaussian
 * sum (an upper bound otherwise). The product of the scalings is |coef|; the
 * sign of coef is put on direction 0. Each scaled factor is projected to the
 * kernel MRA as one function (k_prec = prec/10, as in ConvolutionOperator) and
 * expanded into an operator tree; the trees are not shared between terms.
 *
 * The band screening in ConvolutionCalculator uses the band widths of all
 * directions, so the factors may differ arbitrarily between directions.
 *
 * Common depth: in 1D the non-standard form needs the scaling-scaling (T) block
 * of an operator only at the coarsest scale, so an operator tree ends where the
 * wavelet blocks of its kernel vanish. A D-dimensional component with wavelets in
 * one direction needs the T blocks of the other directions at the same scale.
 * Each factor's tree is therefore rebuilt with its T blocks (above the band
 * threshold prec/(8 2^n)) down to the largest depth of the other factors of the
 * term. Without this, a wide factor combined with a narrow one, or the smooth
 * tail of a factor with a cusp (Slater), loses accuracy (e.g. 6e-3 instead of
 * 3e-6 at prec 1e-5). Isotropic one-Gaussian terms are not affected.
 *
 * See SeparableKernels.h for builders (Slater function as a Gaussian sum,
 * two-term heat-kernel identity, one Landau level).
 */
template <int D> class SeparableConvolution final : public ConvolutionOperator<D> {
public:
    SeparableConvolution(const MultiResolutionAnalysis<D> &mra, const SeparableKernel<D> &kernel, double prec);
    SeparableConvolution(const MultiResolutionAnalysis<D> &mra, const SeparableKernel<D> &kernel, double prec, int root, int reach);
    SeparableConvolution(const SeparableConvolution &oper) = delete;
    SeparableConvolution &operator=(const SeparableConvolution &oper) = delete;
    ~SeparableConvolution() override = default;

protected:
    void initializeSeparable(const SeparableKernel<D> &kernel, double k_prec, double o_prec);
};

} // namespace mrcpp
