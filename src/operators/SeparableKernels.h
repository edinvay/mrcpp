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

#include <functional>

#include "SeparableConvolution.h"
#include "functions/GaussExp.h"

namespace mrcpp {

/** @brief 1D Slater kernel e^{-mu|x|}/mu as a sum of Gaussians.
 *
 * @details e^{-mu|x|}/mu = 2/(sqrt(pi) mu) int_0^inf e^{-tau^2} e^{-mu^2 x^2/(4 tau^2)} dtau.
 * With tau = e^u and the trapezoid rule in u (step h):
 *   e^{-mu|x|}/mu ~ sum_k c_k e^{-s_k x^2},
 *   c_k = 2 h/(sqrt(pi) mu) tau_k e^{-tau_k^2},  s_k = mu^2/(4 tau_k^2),  all c_k > 0.
 * This is the Green's function of (-1/2 d^2/dx^2 + mu^2/2) and has L1 norm 2/mu^2.
 * The relative L1 weight of the integrand above tau is e^{-tau^2} and below tau
 * it is 1 - e^{-tau^2} ~ tau^2, so the range is cut at
 *   tau_min = sqrt(prec/2) (narrow end: smooths the cusp over |x| < 2 tau_min/mu),
 *   tau_max = sqrt(ln(2/prec)) (wide end: the tail),
 * each end contributing a relative L1 error of about prec/2. The trapezoid error
 * for h = 0.2 is about 1e-9 relative in L1 (1e-10 pointwise), so h = 0.2 serves
 * prec >= 1e-8; use h = 0.1 below that. Measured relative L1 errors (h = 0.2):
 * prec 1e-4: 3.7e-5 (32 terms), 1e-6: 3.1e-7 (45), 1e-8: 4.5e-9 (57).
 * The relative errors do not depend on mu. The u grid is anchored at u = 0 (tau = 1).
 *
 * @param mu Decay rate (> 0)
 * @param prec Relative L1 precision of the truncation
 * @param h Step in u = ln(tau)
 */
GaussExp<1> slater1d_gauss_exp(double mu, double prec, double h = 0.2);

/** @brief e^{-mu|x|}/mu as a function, the Green's function of (-1/2 d^2/dx^2 + mu^2/2), for a
 * general-kernel factor (SeparableTerm::funcs) with width hint 1/mu. */
std::function<double(double)> slater1d_function(double mu);

/// One-direction kernel R(mu) = (-1/2 d^2/dx^2 + mu^2/2)^{-1} from slater1d_function (projected directly, no Gaussian sum)
SeparableKernel<1> slater1d_kernel(double mu);

/// R_z(mu) (x) I (x) I in 3D with the exact identity in the other directions (dir: the direction of R)
SeparableKernel<3> slater1d_kernel_3d(double mu, int dir = 2);

/** @brief Normalized 1D heat kernel g_t(y) = (2 pi t)^{-1/2} e^{-y^2/(2t)}.
 *
 * @details Convention: g_t is the kernel of e^{t Delta/2} (variance t), int g_t = 1.
 */
GaussExp<1> heat_kernel_1d(double t);

/** @brief Two-term heat-kernel approximation of the 2D identity.
 *
 * @details I ~ 2 e^{t Delta/2} - e^{t Delta}, as kernel
 *   2 g_t(y) g_t(z) - g_{2t}(y) g_{2t}(z),  g_t(y) = (2 pi t)^{-1/2} e^{-y^2/(2t)}.
 * The Fourier symbol is 1 - (1 - e^{-t k^2/2})^2 = 1 - t^2 k^4/4 + O(t^3 k^6), in (0, 1].
 * (In the convention g_t = (4 pi t)^{-1/2} e^{-y^2/(4t)} the same operator has t/2.)
 */
SeparableKernel<2> heat_identity_2term(double t);

/** @brief Kernel of one Landau level, B along x: X(x) (2 g_t(y) g_t(z) - g_{2t}(y) g_{2t}(z)),
 * with X = slater1d_gauss_exp(mu, prec), i.e. R_x(mu) = (-1/2 d^2/dx^2 + mu^2/2)^{-1}
 * along x and the two-term identity in (y,z). Two separable terms sharing the x factor.
 */
SeparableKernel<3> landau_level_kernel(double mu, double t, double prec);

/** @brief Exact kernel of one Landau level, B along x: R_x(mu) (x) I (x) I.
 *
 * @details One separable term, X = slater1d_gauss_exp(mu, prec) in x and the exact
 * identity in y and z (no t, no identity error). See SeparableConvolution for the
 * identity_depth that the y,z structure of the input requires.
 */
SeparableKernel<3> landau_level_kernel_exact(double mu, double prec);

/// The product kernel x_factor(x) * K_yz(y, z), term by term
SeparableKernel<3> tensor_x_yz(const GaussExp<1> &x_factor, const SeparableKernel<2> &yz);

} // namespace mrcpp
