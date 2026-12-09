// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#pragma once

/**
 * @file AMRGridRefinementHandler.hpp
 * @author Léodasce Sewanou (leodasce.sewanou@ens-lyon.fr)
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shambackends/vec.hpp"
#include "shammodels/common/amr/NeighGraph.hpp"
#include "shammodels/ramses/Solver.hpp"
#include "shammodels/ramses/modules/SolverStorage.hpp"
#include "shamrock/amr/AMRCell.hpp"
#include "shamrock/solvergraph/DistributedBuffers.hpp"

namespace shammodels::basegodunov::modules {
    using namespace shamrock::patch;
    using Direction_           = shammodels::basegodunov::modules::Direction;
    using AMRGraphLinkiterator = shammodels::basegodunov::modules::AMRGraph::ro_access;

    template<class Tvec, class TgridVec>
    class AMRGridRefinementHandler {

        class AMRBlockFinder;
        class AMRLowering;

        public:
        using Tscal                      = shambase::VecComponent<Tvec>;
        using Tgridscal                  = shambase::VecComponent<TgridVec>;
        static constexpr u32 dim         = shambase::VectorProperties<Tvec>::dimension;
        static constexpr u32 split_count = shambase::pow_constexpr<dim>(2);

        using Config           = SolverConfig<Tvec, TgridVec>;
        using Storage          = SolverStorage<Tvec, TgridVec, u64>;
        using u_morton         = u64;
        using AMRBlock         = typename Config::AMRBlock;
        using BlockCoord       = shamrock::amr::AMRBlockCoord<TgridVec, 3>;
        using OrientedAMRGraph = OrientedAMRGraph<Tvec, TgridVec>;

        using TgridUint = typename std::make_unsigned<shambase::VecComponent<TgridVec>>::type;

        ShamrockCtx &context;
        Config &solver_config;
        Storage &storage;

        AMRGridRefinementHandler(ShamrockCtx &context, Config &solver_config, Storage &storage)
            : context(context), solver_config(solver_config), storage(storage) {}

        /**
         * @brief Refinement pass of the old AMR
         *
         * @param refine_list output edge, filled with the blocks to refine in each patch
         * @param derefine_list output edge, filled with the blocks to derefine in each patch
         * @return rank_has_block_order_changed true if blocks were added or removed in a patch of
         * this rank, in which case the blocks must be sorted again (see
         * create_reorder_amr_blocks_sequence)
         */
        bool update_refinement_old(
            shamrock::solvergraph::DistributedBuffers<u32> &refine_list,
            shamrock::solvergraph::DistributedBuffers<u32> &derefine_list);

        /**
         * @brief Refinement pass of the new AMR
         *
         * @param refine_list output edge, filled with the blocks to refine in each patch
         * @param derefine_list output edge, filled with the blocks to derefine in each patch
         * @return rank_has_block_order_changed true if blocks were added or removed in a patch of
         * this rank, in which case the blocks must be sorted again (see
         * create_reorder_amr_blocks_sequence)
         */
        bool update_refinement_new(
            shamrock::solvergraph::DistributedBuffers<u32> &refine_list,
            shamrock::solvergraph::DistributedBuffers<u32> &derefine_list);

        private:
        /**
         * @brief Generate the list of blocks that need to be refined or derefined from the refine
         * and derefine flags.
         *
         * A block is derefined only if the 8 blocks starting at it want to be derefined and can be
         * merged. We then need to apply the refinement, apply the changes to the indexes in the
         * derefine list, then apply the derefinement.
         *
         * @param refine_list in: the refine flags of each block, out: the list of blocks to refine
         * @param derefine_list in: the derefine flags of each block, out: the list of blocks to
         * derefine
         */
        void gen_refine_block_changes_old(
            shambase::DistributedData<sham::DeviceBuffer<u32>> &refine_list,
            shambase::DistributedData<sham::DeviceBuffer<u32>> &derefine_list);

        template<class UserAcc>
        bool internal_refine_grid_old(
            shambase::DistributedData<sham::DeviceBuffer<u32>> &&refine_list);

        template<class UserAcc>
        bool internal_derefine_grid_old(
            shambase::DistributedData<sham::DeviceBuffer<u32>> &&derefine_list);

        /**
         * @brief Generate the list of blocks that need to be refined or derefined.
         *
         * We then need to apply the refinement, apply the changes to the indexes in the derefine
         * list, then apply the derefinement.
         *
         * @tparam UserAcc
         * @tparam Fct
         * @tparam T
         * @param refine_list
         * @param derefine_list
         * @param flag_refine_derefine_functor
         * @param args
         */
        template<class UserAcc, class... T>
        void gen_refine_block_changes_new(
            shambase::DistributedData<sham::DeviceBuffer<u32>> &dd_refine_flags,
            shambase::DistributedData<sham::DeviceBuffer<u32>> &dd_derefine_flags,
            T &&...args);

        /**
         * @brief
         */
        void check_geometrical_validity(
            shambase::DistributedData<sham::DeviceBuffer<u32>> &dd_refine_flags,
            shambase::DistributedData<sham::DeviceBuffer<u32>> &dd_derefine_flags);

        /**
         * @brief
         */
        void enforce_two_to_one_refinement_new(
            shambase::DistributedData<sham::DeviceBuffer<u32>> &dd_refine_flags);

        /**
         * @brief
         */
        void enforce_two_to_one_derefinement_new(
            shambase::DistributedData<sham::DeviceBuffer<u32>> &dd_derefine_flags,
            shambase::DistributedData<sham::DeviceBuffer<u32>> &dd_refine_flags);

        template<class UserAcc>
        bool internal_refine_grid_new(
            shambase::DistributedData<sham::DeviceBuffer<u32>> &&dd_refine_flags,
            const AMRInterpMode amr_refine_interp_mode);

        template<class UserAcc>
        bool internal_derefine_grid_new(
            shambase::DistributedData<sham::DeviceBuffer<u32>> &&dd_derefine_flags,
            const AMRInterpMode amr_refine_interp_mode);

        inline PatchScheduler &scheduler() { return shambase::get_check_ref(context.sched); }
    };

} // namespace shammodels::basegodunov::modules
