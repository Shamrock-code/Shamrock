// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file SinkParticlesUpdate.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief
 *
 */

#include "shammodels/sph/modules/SinkParticlesUpdate.hpp"
#include "shammath/sphkernels.hpp"
#include "shammodels/sph/modules/SinkParticlesAddSPHForces.hpp"
#include "shammodels/sph/sink_edges_helper.hpp"
#include "shamrock/solvergraph/FieldRefs.hpp"
#include "shamrock/solvergraph/Indexes.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include "shamsolvergraph/edge/IDataEdgeSerializable.hpp"
#include <vector>

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::SinkParticlesUpdate<Tvec, SPHKernel>::compute_sph_forces() {

    StackEntry stack_loc{};

    auto &sync = scheduler().synchronized_data;
    if (!has_sinks<Tvec>(sync)) {
        return;
    }

    using namespace shamrock;
    using namespace shamrock::patch;
    using namespace shamrock::solvergraph;

    PatchDataLayerLayout &pdl = scheduler().pdl_old();
    const u32 ixyz            = pdl.get_field_idx<Tvec>("xyz");
    const u32 iaxyz_ext       = pdl.get_field_idx<Tvec>("axyz_ext");

    // map the patchdata fields onto field refs
    auto part_counts   = Indexes<u32>::make_shared("part_counts", "N_{\\rm part}");
    auto xyz_refs      = FieldRefs<Tvec>::make_shared("xyz", "\\mathbf{r}");
    auto axyz_ext_refs = FieldRefs<Tvec>::make_shared("axyz_ext", "\\mathbf{a}_{\\rm ext}");

    DDPatchDataFieldRef<Tvec> xyz_field_refs      = {};
    DDPatchDataFieldRef<Tvec> axyz_ext_field_refs = {};
    part_counts->indexes                          = {};

    scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
        part_counts->indexes.add_obj(p.id_patch, pdat.get_obj_cnt());
        xyz_field_refs.add_obj(p.id_patch, std::ref(pdat.get_field<Tvec>(ixyz)));
        axyz_ext_field_refs.add_obj(p.id_patch, std::ref(pdat.get_field<Tvec>(iaxyz_ext)));
    });

    xyz_refs->set_refs(xyz_field_refs);
    axyz_ext_refs->set_refs(axyz_ext_field_refs);

    auto constant_G  = IDataEdge<Tscal>::make_shared("constant_G", "G");
    auto gpart_mass  = IDataEdge<Tscal>::make_shared("gpart_mass", "m_{\\rm part}");
    constant_G->data = solver_config.get_constant_G();
    gpart_mass->data = solver_config.gpart_mass;

    // sink edges
    auto sink_pos
        = sync.template get_edge_ptr<IDataEdgeSerializable<std::vector<Tvec>>>("sink_pos");
    auto sink_mass
        = sync.template get_edge_ptr<IDataEdgeSerializable<std::vector<Tscal>>>("sink_mass");
    auto sink_accr_radii = sync.template get_edge_ptr<IDataEdgeSerializable<std::vector<Tscal>>>(
        "sink_accretion_radius");
    auto sink_acc_sph
        = sync.template get_edge_ptr<IDataEdgeSerializable<std::vector<Tvec>>>("sink_acc_sph");

    SinkParticlesAddSPHForces<Tvec> add_sph_forces{};
    add_sph_forces.set_edges(
        constant_G,
        gpart_mass,
        part_counts,
        xyz_refs,
        sink_pos,
        sink_mass,
        sink_accr_radii,
        axyz_ext_refs,
        sink_acc_sph);
    add_sph_forces.evaluate();
}

using namespace shammath;
template class shammodels::sph::modules::SinkParticlesUpdate<f64_3, M4>;
template class shammodels::sph::modules::SinkParticlesUpdate<f64_3, M6>;
template class shammodels::sph::modules::SinkParticlesUpdate<f64_3, M8>;

template class shammodels::sph::modules::SinkParticlesUpdate<f64_3, C2>;
template class shammodels::sph::modules::SinkParticlesUpdate<f64_3, C4>;
template class shammodels::sph::modules::SinkParticlesUpdate<f64_3, C6>;
