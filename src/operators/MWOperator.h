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

#include <vector>

#include "trees/MultiResolutionAnalysis.h"
#include "trees/BandWidth.h"
#include "trees/OperatorTree.h"
#include "utils/Printer.h"

namespace mrcpp {

/** @class MWOperator
 *
 * @brief Fixme
 *
 * @details Fixme
 *
 */
template <int D> class MWOperator {
public:
    MWOperator(const MultiResolutionAnalysis<D> &mra, int root, int reach)
            : oper_root(root)
            , oper_reach(reach)
            , MRA(mra) {}
    MWOperator(const MWOperator &oper) = delete;
    MWOperator &operator=(const MWOperator &oper) = delete;
    virtual ~MWOperator() = default;

    size_t size() const { return isreal() ? this->oper_exp.size() : this->oper_exp_cplx.size(); }
    int getMaxBandWidth(int depth = -1) const;
    const std::vector<int> &getMaxBandWidths() const { return this->band_max; }

    /** @brief Largest band width over all terms in direction `d` at `depth`.
     *
     * @details Valid after calcBandWidths(); returns -1 for a depth beyond
     * the deepest component.
     */
    int getMaxBandWidth(int depth, int d) const;

    void calcBandWidths(double prec);
    void clearBandWidths();

    int getOperatorRoot() const { return this->oper_root; }
    int getOperatorReach() const { return this->oper_reach; }

    /** @brief Whether the operator stores real coefficients.
     *
     * @note Reports the storage type, not whether the imaginary part vanishes.
     */
    int isreal() const { return this->raw_exp_cplx.empty(); }

    /** @brief Whether the operator stores complex coefficients.
     *
     * @note Reports the storage type, not whether any imaginary part is set.
     */
    int iscomplex() const { return not isreal(); }

    OperatorTree<double> &getComponent(int i, int d);
    const OperatorTree<double> &getComponent(int i, int d) const;

    /** @brief Separable term `i` in direction `d` of a complex kernel.
     *
     * @note Aborts for a real operator; guard with `iscomplex()`.
     */
    OperatorTree<ComplexDouble> &getComponentCplx(int i, int d);
    const OperatorTree<ComplexDouble> &getComponentCplx(int i, int d) const;

    /** @brief Whether separable term `i` is the identity in direction `d`.
     *
     * @details An identity direction has no operator tree (null in the real
     * expansion). In the non-standard form its blocks are exact: T and A are the
     * unit matrix at translation 0 on every scale, B and C vanish. Its band width
     * is 0 (T, A) and -1 (B, C) at every depth up to MaxDepth.
     *
     * @note Inline and unchecked: used in the innermost apply loop. Operators
     * without identity directions (and complex ones) stop at the first test.
     */
    bool isIdentity(int i, int d) const { return this->identity_bw != nullptr and this->oper_exp[i][d] == nullptr; }

    /** @brief Band width of separable term `i` in direction `d`.
     *
     * @details Reads from whichever expansion is populated, so callers that
     * only need the band do not have to know the scalar.
     */
    const BandWidth &getBandWidth(int i, int d) const;

    /** @note Real expansions only; aborts on a complex operator. */
    std::array<OperatorTree<double> *, D> &operator[](int i) {
        if (iscomplex()) MSG_ABORT("operator[] is not available for a complex expansion");
        if (i < 0 or static_cast<size_t>(i) >= this->oper_exp.size()) MSG_ABORT("Index out of bounds");
        return this->oper_exp[i];
    }
    const std::array<OperatorTree<double> *, D> &operator[](int i) const {
        if (iscomplex()) MSG_ABORT("operator[] is not available for a complex expansion");
        if (i < 0 or static_cast<size_t>(i) >= this->oper_exp.size()) MSG_ABORT("Index out of bounds");
        return this->oper_exp[i];
    }

protected:
    int oper_root;
    int oper_reach;
    MultiResolutionAnalysis<D> MRA;
    std::vector<std::array<OperatorTree<double> *, D>> oper_exp;
    std::vector<std::unique_ptr<OperatorTree<double>>> raw_exp;
    std::vector<std::array<OperatorTree<ComplexDouble> *, D>> oper_exp_cplx;
    std::vector<std::unique_ptr<OperatorTree<ComplexDouble>>> raw_exp_cplx;
    std::vector<int> band_max;
    std::vector<std::array<int, D>> band_max_dir; ///< per depth: largest band width in each direction
    std::unique_ptr<BandWidth> identity_bw;       ///< band of an identity direction, set by assignIdentity

    MultiResolutionAnalysis<2> getOperatorMRA() const;

    void initOperExp(int M);
    void assign(int i, int d, OperatorTree<double> *oper) { this->oper_exp[i][d] = oper; }
    void assign(int i, int d, OperatorTree<ComplexDouble> *oper) { this->oper_exp_cplx[i][d] = oper; }
    void assignIdentity(int i, int d); ///< real expansions only
};

} // namespace mrcpp
