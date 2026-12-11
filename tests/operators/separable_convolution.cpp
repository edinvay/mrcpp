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

#include "catch2/catch_all.hpp"

#include <cmath>
#include <functional>
#include <memory>

#include "core/InterpolatingBasis.h"
#include "functions/GaussExp.h"
#include "functions/GaussFunc.h"
#include "operators/PoissonKernel.h"
#include "operators/PoissonOperator.h"
#include "operators/SeparableConvolution.h"
#include "operators/SeparableKernels.h"
#include "trees/FunctionTreeVector.h"
#include "treebuilders/add.h"
#include "treebuilders/apply.h"
#include "treebuilders/grid.h"
#include "treebuilders/project.h"
#include "trees/FunctionTree.h"
#include "utils/omp_utils.h"

using namespace mrcpp;

namespace separable_convolution {

const double prec = 1.0e-5;
const int order = 5;
const double a = 2.0; // input f(r) = prod_d sqrt(a/pi) exp(-a (r_d - r0_d)^2)
const Coord<3> r0{0.2, 0.05, -0.1};

MultiResolutionAnalysis<3> makeMRA() {
    BoundingBox<3> world(-3, {-1, -1, -1}, {2, 2, 2}); // [-8, 8]^3
    return MultiResolutionAnalysis<3>(world, InterpolatingBasis(order));
}

void projectInput(FunctionTree<3> &f_tree) {
    GaussFunc<3> f_func(a, std::pow(a / pi, 1.5), r0);
    build_grid(f_tree, f_func);
    project(prec, f_tree, f_func);
}

double relDiff(FunctionTree<3> &g, FunctionTree<3> &ref) {
    FunctionTree<3> diff(g.getMRA());
    add(prec / 10.0, diff, 1.0, g, -1.0, ref);
    return std::sqrt(diff.getSquareNorm() / ref.getSquareNorm());
}

// (a) The Poisson Gaussian expansion, given as separable terms, reproduces PoissonOperator
TEST_CASE("Separable convolution: isotropic Poisson kernel", "[separable_convolution_isotropic], [separable_convolution], [mw_operator]") {
    auto mra = makeMRA();
    // Same kernel as PoissonOperator(mra, prec) builds internally
    double k_prec = prec / 10.0;
    PoissonKernel p_kern(k_prec, mra.calcMinDistance(k_prec), mra.calcMaxDistance());
    SeparableKernel<3> s_kern;
    for (size_t m = 0; m < p_kern.size(); m++) {
        SeparableTerm<3> term;
        term.coef = p_kern.getCoef(m);
        for (int d = 0; d < 3; d++) {
            term.factors[d] = GaussExp<1>();
            term.factors[d].append(GaussFunc<1>(p_kern.getExp(m)[0], 1.0));
        }
        s_kern.push_back(term);
    }
    PoissonOperator P(mra, prec);
    SeparableConvolution<3> S(mra, s_kern, prec);
    REQUIRE(S.size() == P.size());

    FunctionTree<3> f_tree(mra);
    projectInput(f_tree);
    FunctionTree<3> g_P(mra), g_S(mra);
    apply(prec, g_P, P, f_tree);
    apply(prec, g_S, S, f_tree);
    double err = relDiff(g_S, g_P);
    INFO("rel diff separable vs Poisson = " << err);
    REQUIRE(err < prec);
}

// (b) Anisotropic Gaussian terms of both signs; the widest factor is not in direction 0.
// e^{-b u^2} * G_a = sqrt(a/(a+b)) e^{-a b/(a+b) w^2} * sqrt(a/pi) ... per direction.
TEST_CASE("Separable convolution: anisotropic Gaussians", "[separable_convolution_anisotropic], [separable_convolution], [mw_operator]") {
    auto mra = makeMRA();
    const std::vector<double> coef{1.0, -0.4};
    // Narrow and wide factors in the same term: the wide factor's operator tree
    // must reach the depth of the narrow one (before that fix: rel err 6e-3)
    const std::vector<std::array<double, 3>> beta{{50.0, 0.05, 2.0}, {10.0, 3.0, 0.02}};

    SeparableKernel<3> kern;
    GaussExp<3> g_func;
    for (size_t m = 0; m < coef.size(); m++) {
        SeparableTerm<3> term;
        term.coef = coef[m];
        std::array<double, 3> gamma;
        double c = coef[m] * std::pow(a / pi, 1.5);
        for (int d = 0; d < 3; d++) {
            term.factors[d].append(GaussFunc<1>(beta[m][d], 1.0));
            gamma[d] = a * beta[m][d] / (a + beta[m][d]);
            c *= std::sqrt(pi / (a + beta[m][d]));
        }
        kern.push_back(term);
        g_func.append(GaussFunc<3>(gamma, c, r0));
    }
    SeparableConvolution<3> S(mra, kern, prec);

    FunctionTree<3> f_tree(mra);
    projectInput(f_tree);
    FunctionTree<3> g_tree(mra);
    apply(prec, g_tree, S, f_tree);

    FunctionTree<3> g_ref(mra);
    build_grid(g_ref, g_func);
    project(prec / 10.0, g_ref, g_func);
    double err = relDiff(g_tree, g_ref);
    INFO("rel err anisotropic = " << err);
    REQUIRE(err < 10.0 * prec);
}

// Analytic (e^{-mu|x|}/mu) * G_a(x):
//   1/(2 mu) e^{-a x^2} [erfcx(mu/(2 sqrt a) - sqrt(a) x) + erfcx(mu/(2 sqrt a) + sqrt(a) x)],
// with e^{-a x^2} erfcx(z) = 2 e^{mu^2/(4a) -+ mu x} - e^{-a x^2} erfcx(-z) for z < 0.
double slaterGauss(double mu, double x) {
    double sa = std::sqrt(a);
    // z^2 - a x^2 = mu^2/(4a) -+ mu x: combine the exponents to avoid overflow
    auto part = [&](double z, double sgn) {
        double e = std::exp(mu * mu / (4.0 * a) - sgn * mu * x);
        if (z >= 0.0) return e * std::erfc(z);
        return e * (2.0 - std::erfc(-z));
    };
    double z1 = mu / (2.0 * sa) - sa * x;
    double z2 = mu / (2.0 * sa) + sa * x;
    return (part(z1, 1.0) + part(z2, -1.0)) / (2.0 * mu);
}

// Normalized Gaussian G_a convolved with g_t (variance t): normalized Gaussian of exponent a/(1+2at)
double heatGauss(double t, double w) {
    double ap = a / (1.0 + 2.0 * a * t);
    return std::sqrt(ap / pi) * std::exp(-ap * w * w);
}

// (c) One Landau level, X_mu(x) (x) two-term identity(y,z), against the true Slater-Gaussian
// convolution, so the error of the Gaussian-sum fit is included
void applySlater(double mu, int reach) {
    auto mra = makeMRA();
    const double t = 1.0e-2;
    {
        auto kern = landau_level_kernel(mu, t, prec);
        std::unique_ptr<SeparableConvolution<3>> S_ptr;
        if (reach < 0) S_ptr = std::make_unique<SeparableConvolution<3>>(mra, kern, prec);
        else S_ptr = std::make_unique<SeparableConvolution<3>>(mra, kern, prec, mra.getRootScale(), reach);
        auto &S = *S_ptr;
        REQUIRE(S.size() == 2);

        FunctionTree<3> f_tree(mra);
        projectInput(f_tree);
        FunctionTree<3> g_tree(mra);
        apply(prec, g_tree, S, f_tree);

        std::function<double(const Coord<3> &)> ref = [mu, t](const Coord<3> &r) {
            double x = r[0] - r0[0], y = r[1] - r0[1], z = r[2] - r0[2];
            double yz = 2.0 * heatGauss(t, y) * heatGauss(t, z) - heatGauss(2.0 * t, y) * heatGauss(2.0 * t, z);
            return slaterGauss(mu, x) * yz;
        };
        FunctionTree<3> g_ref(mra);
        build_grid(g_ref, g_tree);
        project<3, double>(prec / 10.0, g_ref, ref);
        double err = relDiff(g_tree, g_ref);
        INFO("mu = " << mu << ", reach = " << reach << ", rel err vs analytic = " << err);
        REQUIRE(err < 10.0 * prec);
    }
}

TEST_CASE("Separable convolution: Slater x two-term identity", "[separable_convolution_slater], [separable_convolution], [mw_operator]") {
    SECTION("mu = 1.5") { applySlater(1.5, -1); }
    SECTION("mu = 3") { applySlater(3.0, -1); }
    // Long tail across the whole box (before the common-depth T blocks: rel err 1.7e-4)
    SECTION("mu = 0.5") { applySlater(0.5, -1); }
    // Same through the (root, reach) constructor, kernel domain |u| < 32
    SECTION("mu = 0.5, root/reach constructor") { applySlater(0.5, 3); }
}

// (d) Result independent of the number of OpenMP threads
TEST_CASE("Separable convolution: thread invariance", "[separable_convolution_threads], [separable_convolution], [mw_operator]") {
    auto mra = makeMRA();
    SeparableConvolution<3> S(mra, landau_level_kernel(1.0, 1.0e-2, prec), prec);
    FunctionTree<3> f_tree(mra);
    projectInput(f_tree);

    int saved = mrcpp::max_threads;
    std::vector<int> nodes;
    std::vector<double> norms;
    for (int n : {1, 4}) {
        set_max_threads(n);
        FunctionTree<3> g_tree(mra);
        apply(prec, g_tree, S, f_tree);
        nodes.push_back(g_tree.getNNodes());
        norms.push_back(g_tree.getSquareNorm());
    }
    set_max_threads(saved);
    REQUIRE(nodes[0] == nodes[1]);
    REQUIRE(norms[0] == Catch::Approx(norms[1]).epsilon(1.0e-12));
}

} // namespace separable_convolution
