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

#include "SeparableConvolution.h"

#include <algorithm>
#include <cmath>
#include <memory>

#include "core/InterpolatingBasis.h"
#include "core/LegendreBasis.h"
#include "functions/Gaussian.h"
#include "treebuilders/CrossCorrelationCalculator.h"
#include "treebuilders/OperatorAdaptor.h"
#include "treebuilders/TreeAdaptor.h"
#include "treebuilders/TreeBuilder.h"
#include "treebuilders/grid.h"
#include "treebuilders/project.h"
#include "trees/OperatorTree.h"
#include "utils/Printer.h"
#include "utils/math_utils.h"

namespace mrcpp {

namespace {
/* Operator adaptor that, besides the usual OperatorAdaptor rule (split row/column 0
 * nodes with non-zero wavelet parts), keeps splitting row/column 0 nodes down to a
 * minimum depth wherever the scaling-scaling (T) block is above the band threshold
 * prec / (8 * 2^depth) used by OperatorTree::calcBandWidth. */
class DepthOperatorAdaptor final : public TreeAdaptor<2, double> {
public:
    DepthOperatorAdaptor(double prec, int maxScale, int minDepth)
            : TreeAdaptor<2, double>(maxScale)
            , prec(prec)
            , minDepth(minDepth) {}

protected:
    double prec;
    int minDepth;

    bool splitNode(const MWNode<2, double> &node) const override {
        const auto &idx = node.getNodeIndex();
        if (idx[0] != 0 and idx[1] != 0) return false;
        for (int i = 1; i < 4; i++)
            if (node.getComponentNorm(i) > 0.0) return true;
        int depth = node.getDepth();
        if (depth + 1 >= this->minDepth) return false;
        double thrs = std::max(MachinePrec, this->prec / (8.0 * (1 << depth)));
        return node.getComponentNorm(0) > thrs;
    }
};
} // namespace

template <int D>
SeparableConvolution<D>::SeparableConvolution(const MultiResolutionAnalysis<D> &mra, const SeparableKernel<D> &kernel, double prec)
        : ConvolutionOperator<D>(mra) {
    int oldlevel = Printer::setPrintLevel(0);
    this->setBuildPrec(prec);
    initializeSeparable(kernel, prec / 10.0, prec);
    Printer::setPrintLevel(oldlevel);
}

template <int D>
SeparableConvolution<D>::SeparableConvolution(const MultiResolutionAnalysis<D> &mra, const SeparableKernel<D> &kernel, double prec, int root, int reach)
        : ConvolutionOperator<D>(mra, root, reach) {
    int oldlevel = Printer::setPrintLevel(0);
    this->setBuildPrec(prec);
    initializeSeparable(kernel, prec / 100.0, prec);
    Printer::setPrintLevel(oldlevel);
}

template <int D> void SeparableConvolution<D>::initializeSeparable(const SeparableKernel<D> &kernel, double k_prec, double o_prec) {
    if (kernel.empty()) MSG_ABORT("Empty separable kernel");
    auto k_mra = this->getKernelMRA();
    auto o_mra = this->getOperatorMRA();

    TreeBuilder<2> builder;
    OperatorAdaptor<double> adaptor(o_prec, o_mra.getMaxScale());

    for (const auto &term : kernel) {
        if (term.coef == 0.0) MSG_ABORT("Separable term with zero coefficient");
        std::array<double, D> nu;
        double prod = std::abs(term.coef);
        for (int d = 0; d < D; d++) {
            const auto &F = term.factors[d];
            if (F.size() == 0) MSG_ABORT("Empty factor in separable term");
            nu[d] = 0.0;
            for (size_t k = 0; k < F.size(); k++) nu[d] += std::abs(F.getCoef(k)) * std::sqrt(pi / F.getFunc(k).getExp()[0]);
            prod *= nu[d];
        }
        double G = std::pow(prod, 1.0 / D);

        // Project the D balanced factors and expand each into an operator tree
        std::array<std::unique_ptr<FunctionTree<1>>, D> k_trees;
        std::array<std::unique_ptr<OperatorTree<double>>, D> o_trees;
        for (int d = 0; d < D; d++) {
            double s = G / nu[d];
            if (d == 0) s = std::copysign(s, term.coef);
            GaussExp<1> k_func = term.factors[d];
            k_func *= s;

            k_trees[d] = std::make_unique<FunctionTree<1>>(k_mra);
            mrcpp::build_grid(*k_trees[d], k_func);      // Empty grid adapted to each Gaussian's width
            mrcpp::project(k_prec, *k_trees[d], k_func); // The whole factor as one 1D kernel

            CrossCorrelationCalculator calculator(*k_trees[d]);
            o_trees[d] = std::make_unique<OperatorTree<double>>(o_mra, o_prec);
            builder.build(*o_trees[d], calculator, adaptor, -1);
        }

        // Common depth. An operator tree ends where the wavelet parts of its factor
        // vanish: in 1D, the non-standard form needs the scaling-scaling (T) block
        // only at the coarsest scale. In D dimensions, a component with wavelets in
        // one direction uses the T blocks of the other directions at the same scale,
        // for every translation in their band. Without this, a smooth (wide) factor
        // combined with a narrow one, or the smooth tail of a factor that is deep only
        // near the diagonal (a cusp), loses those components at the finer scales.
        // So each factor is rebuilt with its T blocks down to the largest depth of the
        // other factors of the term (where they still have wavelet blocks).
        std::array<int, D> depths;
        for (int d = 0; d < D; d++) depths[d] = o_trees[d]->getDepth();
        for (int d = 0; D > 1 and d < D; d++) {
            int depth = 0;
            for (int e = 0; e < D; e++)
                if (e != d) depth = std::max(depth, depths[e]);
            DepthOperatorAdaptor d_adaptor(o_prec, o_mra.getMaxScale(), depth);
            CrossCorrelationCalculator calculator(*k_trees[d]);
            o_trees[d] = std::make_unique<OperatorTree<double>>(o_mra, o_prec);
            builder.build(*o_trees[d], calculator, d_adaptor, -1);
        }

        for (int d = 0; d < D; d++) {
            o_trees[d]->mwTransform(BottomUp);
            o_trees[d]->calcSquareNorm();
            o_trees[d]->setupOperNodeCache();
            this->raw_exp.push_back(std::move(o_trees[d]));
        }
    }

    int M = static_cast<int>(kernel.size());
    this->initOperExp(M);
    for (int i = 0; i < M; i++)
        for (int d = 0; d < D; d++) this->assign(i, d, this->raw_exp[D * i + d].get());
}

template class SeparableConvolution<1>;
template class SeparableConvolution<2>;
template class SeparableConvolution<3>;

} // namespace mrcpp
