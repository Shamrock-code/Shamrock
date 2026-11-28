// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file ExternalForces.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief
 *
 */

#include "shambase/memory.hpp"
#include "shambackends/kernel_call.hpp"
#include "shambackends/kernel_call_distrib.hpp"
#include "shamcomm/logs.hpp"
#include "shammath/sphkernels.hpp"
#include "shammodels/common/modules/AddForceCentralGravPotential.hpp"
#include "shammodels/common/modules/AddForceLenseThirring.hpp"
#include "shammodels/common/modules/AddForcePaczynskiWiita.hpp"
#include "shammodels/common/modules/AddForceShearingBoxInertialPart.hpp"
#include "shammodels/common/modules/AddForceShearingBoxNonInertial.hpp"
#include "shammodels/common/modules/AddForceVelocityDissipation.hpp"
#include "shammodels/common/modules/AddForceVerticalDiscPotential.hpp"
#include "shammodels/sph/modules/ExternalForces.hpp"
#include "shammodels/sph/modules/SinkParticlesUpdate.hpp"
#include "shamsolvergraph/SolverGraph.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include "shamsolvergraph/node/INode.hpp"
#include "shamsolvergraph/node/NodeSetEdge.hpp"
#include "shamsolvergraph/node/OperationSequence.hpp"

namespace shambase {

    template<class T>
    std::shared_ptr<T> to_shared(T &&t) {
        return std::make_shared<T>(std::forward<T>(t));
    }
} // namespace shambase

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::ExternalForces<Tvec, SPHKernel>::compute_ext_forces_indep_v() {

    StackEntry stack_loc{};

    using namespace shamrock;
    using namespace shamrock::patch;

    PatchDataLayerLayout &pdl = scheduler().pdl_old();

    const u32 iaxyz_ext = pdl.get_field_idx<Tvec>("axyz_ext");
    modules::SinkParticlesUpdate<Tvec, SPHKernel> sink_update(context, solver_config, storage);

    scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
        PatchDataField<Tvec> &field = pdat.get_field<Tvec>(iaxyz_ext);
        field.field_raz();
    });

    sink_update.compute_sph_forces();

    if (solver_config.ext_force_config.ext_forces.empty()) {
        return;
    }

    auto field_xyz = shamrock::solvergraph::FieldRefs<Tvec>::make_shared("", "");

    shamrock::solvergraph::NodeSetEdge<shamrock::solvergraph::FieldRefs<Tvec>> set_field_xyz(
        [&](shamrock::solvergraph::FieldRefs<Tvec> &field_xyz_edge) {
            shamrock::solvergraph::DDPatchDataFieldRef<Tvec> field_xyz_refs = {};
            scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                auto &field = pdat.get_field<Tvec>(0);
                field_xyz_refs.add_obj(p.id_patch, std::ref(field));
            });
            field_xyz_edge.set_refs(field_xyz_refs);
        });
    set_field_xyz.set_edges(field_xyz);
    set_field_xyz.evaluate();

    auto field_axyz_ext = shamrock::solvergraph::FieldRefs<Tvec>::make_shared("", "");

    shamrock::solvergraph::NodeSetEdge<shamrock::solvergraph::FieldRefs<Tvec>> set_field_axyz_ext(
        [&](shamrock::solvergraph::FieldRefs<Tvec> &field_axyz_ext_edge) {
            shamrock::solvergraph::DDPatchDataFieldRef<Tvec> field_axyz_ext_refs = {};
            scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                auto &field = pdat.get_field<Tvec>(iaxyz_ext);
                field_axyz_ext_refs.add_obj(p.id_patch, std::ref(field));
            });
            field_axyz_ext_edge.set_refs(field_axyz_ext_refs);
        });
    set_field_axyz_ext.set_edges(field_axyz_ext);
    set_field_axyz_ext.evaluate();

    auto sizes = shamrock::solvergraph::Indexes<u32>::make_shared("", "");

    shamrock::solvergraph::NodeSetEdge<shamrock::solvergraph::Indexes<u32>> set_sizes(
        [&](shamrock::solvergraph::Indexes<u32> &sizes) {
            sizes.indexes = {};
            scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                sizes.indexes.add_obj(p.id_patch, pdat.get_obj_cnt());
            });
        });
    set_sizes.set_edges(sizes);
    set_sizes.evaluate();

    auto add_forces = add_forces_indep_v(field_xyz, sizes, field_axyz_ext);
    if (add_forces) {
        add_forces->evaluate();
    }
}

template<class Tvec, template<class> class SPHKernel>
std::shared_ptr<shamrock::solvergraph::INode> shammodels::sph::modules::
    ExternalForces<Tvec, SPHKernel>::add_forces_indep_v(
        std::shared_ptr<shamrock::solvergraph::IFieldSpan<Tvec>> field_xyz,
        std::shared_ptr<shamrock::solvergraph::Indexes<u32>> sizes,
        std::shared_ptr<shamrock::solvergraph::IFieldSpan<Tvec>> field_axyz_ext) {

    using namespace shamrock::solvergraph;

    auto constant_G  = IDataEdge<Tscal>::make_shared("G", "G");
    auto constant_c  = IDataEdge<Tscal>::make_shared("c", "c");
    constant_G->data = solver_config.get_constant_G();
    constant_c->data = solver_config.get_constant_c();

    std::vector<std::shared_ptr<INode>> add_ext_forces_seq{};

    for (auto var_force : solver_config.ext_force_config.ext_forces) {
        if (EF_PointMass *ext_force = std::get_if<EF_PointMass>(&var_force.val)) {

            auto central_mass  = IDataEdge<Tscal>::make_shared("M", "M");
            auto central_pos   = IDataEdge<Tvec>::make_shared("r_0", "\\mathbf{r}_0");
            central_mass->data = ext_force->central_mass;
            central_pos->data  = ext_force->central_pos;

            common::modules::AddForceCentralGravPotential<Tvec> add_force_central_grav_potential;
            add_force_central_grav_potential.set_edges(
                constant_G, central_mass, central_pos, field_xyz, sizes, field_axyz_ext);

            add_ext_forces_seq.push_back(
                shambase::to_shared(std::move(add_force_central_grav_potential)));

        } else if (EF_PN_PW *ext_force = std::get_if<EF_PN_PW>(&var_force.val)) {

            auto central_mass  = IDataEdge<Tscal>::make_shared("M", "M");
            auto central_pos   = IDataEdge<Tvec>::make_shared("r_0", "\\mathbf{r}_0");
            central_mass->data = ext_force->central_mass;
            central_pos->data  = ext_force->central_pos;

            common::modules::AddForcePaczynskiWiita<Tvec> add_force_paczynski_wiita;
            add_force_paczynski_wiita.set_edges(
                constant_G,
                constant_c,
                central_mass,
                central_pos,
                field_xyz,
                sizes,
                field_axyz_ext);

            add_ext_forces_seq.push_back(shambase::to_shared(std::move(add_force_paczynski_wiita)));

        } else if (EF_LenseThirring *ext_force = std::get_if<EF_LenseThirring>(&var_force.val)) {

            // only the point mass part, the Lense-Thirring term depends on the velocity
            auto central_mass  = IDataEdge<Tscal>::make_shared("M", "M");
            auto central_pos   = IDataEdge<Tvec>::make_shared("r_0", "\\mathbf{r}_0");
            central_mass->data = ext_force->central_mass;
            central_pos->data  = ext_force->central_pos;

            common::modules::AddForceCentralGravPotential<Tvec> add_force_central_grav_potential;
            add_force_central_grav_potential.set_edges(
                constant_G, central_mass, central_pos, field_xyz, sizes, field_axyz_ext);

            add_ext_forces_seq.push_back(
                shambase::to_shared(std::move(add_force_central_grav_potential)));

        } else if (
            EF_ShearingBoxForce *ext_force = std::get_if<EF_ShearingBoxForce>(&var_force.val)) {

            auto eta  = IDataEdge<Tscal>::make_shared("eta", "\\eta");
            eta->data = ext_force->eta;

            common::modules::AddForceShearingBoxInertialPart<Tvec>
                add_force_shearing_box_inertial_part{};
            add_force_shearing_box_inertial_part.set_edges(eta, field_xyz, sizes, field_axyz_ext);

            add_ext_forces_seq.push_back(
                shambase::to_shared(std::move(add_force_shearing_box_inertial_part)));

        } else if (
            EF_VerticalDiscPotential *ext_force
            = std::get_if<EF_VerticalDiscPotential>(&var_force.val)) {

            auto central_mass  = IDataEdge<Tscal>::make_shared("M", "M");
            auto R0            = IDataEdge<Tscal>::make_shared("R_0", "R_0");
            central_mass->data = ext_force->central_mass;
            R0->data           = ext_force->R0; // no support for offset yet

            common::modules::AddForceVerticalDiscPotential<Tvec> add_force_vertical_disc_potential;
            add_force_vertical_disc_potential.set_edges(
                constant_G, central_mass, R0, field_xyz, sizes, field_axyz_ext);

            add_ext_forces_seq.push_back(
                shambase::to_shared(std::move(add_force_vertical_disc_potential)));

        } else if (
            EF_VelocityDissipation *ext_force
            = std::get_if<EF_VelocityDissipation>(&var_force.val)) {
            // velocity dependent, see add_forces_dep_v
        } else {
            shambase::throw_unimplemented("this force is not handled, yet ...");
        }
    }

    if (add_ext_forces_seq.empty()) {
        return nullptr;
    }

    return std::make_shared<OperationSequence>(
        "Add external forces (indep. of v)", std::move(add_ext_forces_seq));
}

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::ExternalForces<Tvec, SPHKernel>::add_ext_forces() {

    StackEntry stack_loc{};

    sham::DeviceQueue &q = shamsys::instance::get_compute_scheduler().get_queue();

    using namespace shamrock;
    using namespace shamrock::patch;

    PatchDataLayerLayout &pdl = scheduler().pdl_old();

    const u32 iaxyz     = pdl.get_field_idx<Tvec>("axyz");
    const u32 ivxyz     = pdl.get_field_idx<Tvec>("vxyz");
    const u32 iaxyz_ext = pdl.get_field_idx<Tvec>("axyz_ext");

    scheduler().for_each_patchdata_nonempty([&](Patch cur_p, PatchDataLayer &pdat) {
        sham::DeviceBuffer<Tvec> &buf_axyz     = pdat.get_field_buf_ref<Tvec>(iaxyz);
        sham::DeviceBuffer<Tvec> &buf_axyz_ext = pdat.get_field_buf_ref<Tvec>(iaxyz_ext);

        sham::kernel_call(
            q,
            sham::MultiRef{buf_axyz_ext},
            sham::MultiRef{buf_axyz},
            pdat.get_obj_cnt(),
            [](u32 gid, const Tvec *__restrict axyz_ext, Tvec *__restrict axyz) {
                axyz[gid] += axyz_ext[gid];
            });
    });

    if (solver_config.ext_force_config.ext_forces.empty()) {
        return; // skip if no external forces
    }

    using namespace shamrock::solvergraph;

    auto field_xyz   = FieldRefs<Tvec>::make_shared("", "");
    auto field_vxyz  = FieldRefs<Tvec>::make_shared("", "");
    auto field_axyz  = FieldRefs<Tvec>::make_shared("", "");
    auto field_sizes = Indexes<u32>::make_shared("", "");

    {
        DDPatchDataFieldRef<Tvec> field_xyz_refs  = {};
        DDPatchDataFieldRef<Tvec> field_vxyz_refs = {};
        DDPatchDataFieldRef<Tvec> field_axyz_refs = {};
        field_sizes->indexes                      = {};
        scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
            field_xyz_refs.add_obj(p.id_patch, std::ref(pdat.get_field<Tvec>(0)));
            field_vxyz_refs.add_obj(p.id_patch, std::ref(pdat.get_field<Tvec>(ivxyz)));
            field_axyz_refs.add_obj(p.id_patch, std::ref(pdat.get_field<Tvec>(iaxyz)));
            field_sizes->indexes.add_obj(p.id_patch, pdat.get_obj_cnt());
        });
        field_xyz->set_refs(field_xyz_refs);
        field_vxyz->set_refs(field_vxyz_refs);
        field_axyz->set_refs(field_axyz_refs);
    }

    auto add_forces = add_forces_dep_v(field_xyz, field_vxyz, field_sizes, field_axyz);
    if (add_forces) {
        add_forces->evaluate();
    }
}

template<class Tvec, template<class> class SPHKernel>
std::shared_ptr<shamrock::solvergraph::INode> shammodels::sph::modules::
    ExternalForces<Tvec, SPHKernel>::add_forces_dep_v(
        std::shared_ptr<shamrock::solvergraph::IFieldSpan<Tvec>> field_xyz,
        std::shared_ptr<shamrock::solvergraph::IFieldSpan<Tvec>> field_vxyz,
        std::shared_ptr<shamrock::solvergraph::Indexes<u32>> field_sizes,
        std::shared_ptr<shamrock::solvergraph::IFieldSpan<Tvec>> field_axyz) {

    using namespace shamrock::solvergraph;

    std::vector<std::shared_ptr<INode>> add_ext_forces_seq{};

    for (auto var_force : solver_config.ext_force_config.ext_forces) {

        if (EF_PointMass *ext_force = std::get_if<EF_PointMass>(&var_force.val)) {

        } else if (EF_PN_PW *ext_force = std::get_if<EF_PN_PW>(&var_force.val)) {

        } else if (EF_LenseThirring *ext_force = std::get_if<EF_LenseThirring>(&var_force.val)) {

            auto constant_G   = IDataEdge<Tscal>::make_shared("G", "G");
            auto constant_c   = IDataEdge<Tscal>::make_shared("c", "c");
            auto cmass        = IDataEdge<Tscal>::make_shared("M", "M");
            auto central_pos  = IDataEdge<Tvec>::make_shared("r_0", "\\mathbf{r}_0");
            auto central_vel  = IDataEdge<Tvec>::make_shared("v_0", "\\mathbf{v}_0");
            auto a_spin       = IDataEdge<Tscal>::make_shared("a", "a");
            auto dir_spin     = IDataEdge<Tvec>::make_shared("dir_spin", "\\hat{\\mathbf{S}}");
            constant_G->data  = solver_config.get_constant_G();
            constant_c->data  = solver_config.get_constant_c();
            cmass->data       = ext_force->central_mass;
            central_pos->data = ext_force->central_pos;
            // central_vel is intentionally not set: the external force's central object is
            // stationary, so central_vel stays null.
            a_spin->data   = ext_force->a_spin;
            dir_spin->data = ext_force->dir_spin;

            auto add_force_lense_thirring
                = std::make_shared<shammodels::common::modules::AddForceLenseThirring<Tvec>>();
            add_force_lense_thirring->set_edges(
                constant_G,
                constant_c,
                cmass,
                central_pos,
                central_vel,
                a_spin,
                dir_spin,
                field_xyz,
                field_vxyz,
                field_sizes,
                field_axyz);

            add_ext_forces_seq.push_back(add_force_lense_thirring);

        } else if (
            EF_ShearingBoxForce *ext_force = std::get_if<EF_ShearingBoxForce>(&var_force.val)) {

            auto Omega_0  = IDataEdge<Tscal>::make_shared("Omega_0", "\\Omega_0");
            auto q        = IDataEdge<Tscal>::make_shared("q", "q");
            Omega_0->data = ext_force->Omega_0;
            q->data       = ext_force->q;

            auto add_force_shearing_box_non_inertial = std::make_shared<
                shammodels::common::modules::AddForceShearingBoxNonInertial<Tvec>>();
            add_force_shearing_box_non_inertial->set_edges(
                Omega_0, q, field_xyz, field_vxyz, field_sizes, field_axyz);

            add_ext_forces_seq.push_back(add_force_shearing_box_non_inertial);

        } else if (
            EF_VerticalDiscPotential *ext_force
            = std::get_if<EF_VerticalDiscPotential>(&var_force.val)) {
        } else if (
            EF_VelocityDissipation *ext_force
            = std::get_if<EF_VelocityDissipation>(&var_force.val)) {

            auto eta  = IDataEdge<Tscal>::make_shared("eta", "\\eta");
            eta->data = ext_force->eta;

            auto add_force_velocity_dissipation = std::make_shared<
                shammodels::common::modules::AddForceVelocityDissipation<Tvec>>();
            add_force_velocity_dissipation->set_edges(eta, field_vxyz, field_sizes, field_axyz);

            add_ext_forces_seq.push_back(add_force_velocity_dissipation);

        } else {
            shambase::throw_unimplemented("this force is not handled, yet ...");
        }
    }

    if (add_ext_forces_seq.empty()) {
        return nullptr;
    }

    return std::make_shared<OperationSequence>(
        "Add external forces (dep. on v)", std::move(add_ext_forces_seq));
}

using namespace shammath;
template class shammodels::sph::modules::ExternalForces<f64_3, M4>;
template class shammodels::sph::modules::ExternalForces<f64_3, M6>;
template class shammodels::sph::modules::ExternalForces<f64_3, M8>;

template class shammodels::sph::modules::ExternalForces<f64_3, C2>;
template class shammodels::sph::modules::ExternalForces<f64_3, C4>;
template class shammodels::sph::modules::ExternalForces<f64_3, C6>;
