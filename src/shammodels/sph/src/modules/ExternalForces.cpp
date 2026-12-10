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
#include "shamrock/solvergraph/NodeXPY.hpp"
#include "shamrock/solvergraph/SetFieldValue.hpp"
#include "shamsolvergraph/SolverGraph.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include "shamsolvergraph/node/INode.hpp"
#include "shamsolvergraph/node/NodeSetEdge.hpp"
#include "shamsolvergraph/node/OperationIf.hpp"
#include "shamsolvergraph/node/OperationSequence.hpp"

namespace shambase {

    template<class T>
    std::shared_ptr<T> to_shared(T &&t) {
        return std::make_shared<T>(std::forward<T>(t));
    }
} // namespace shambase

template<class T>
std::shared_ptr<shamrock::solvergraph::INode> register_constant_set(
    shamrock::solvergraph::SolverGraph &solver_graph, std::string name, std::function<T()> getter) {
    solver_graph.register_edge(name, shamrock::solvergraph::IDataEdge<T>("", ""));

    solver_graph.register_node(
        "set_" + name,
        shamrock::solvergraph::NodeSetEdge<shamrock::solvergraph::IDataEdge<T>>(
            [getter](shamrock::solvergraph::IDataEdge<T> &edge) {
                edge.data = getter();
            }));

    solver_graph
        .get_node_ref<shamrock::solvergraph::NodeSetEdge<shamrock::solvergraph::IDataEdge<T>>>(
            "set_" + name)
        .set_edges(solver_graph.get_edge_ptr_base(name));

    return solver_graph.get_node_ptr_base("set_" + name);
}

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::ExternalForces<Tvec, SPHKernel>::compute_ext_forces_indep_v() {

    StackEntry stack_loc{};

    using namespace shamrock;
    using namespace shamrock::patch;
    using namespace shamrock::solvergraph;

    SolverGraph solvergraph{};

    PatchDataLayerLayout &pdl = scheduler().pdl_old();

    const u32 iaxyz_ext = pdl.get_field_idx<Tvec>("axyz_ext");

    auto field_xyz      = solvergraph.register_edge("field_xyz", FieldRefs<Tvec>("", ""));
    auto field_axyz_ext = solvergraph.register_edge(
        "field_axyz_ext", FieldRefs<Tvec>("axyz_ext", "\\mathbf{a}_{\\rm ext}"));
    auto sizes = solvergraph.register_edge("sizes", Indexes<u32>("", ""));

    auto set_field_xyz = solvergraph.register_node(
        "set_field_xyz", NodeSetEdge<FieldRefs<Tvec>>([&](FieldRefs<Tvec> &field_xyz_edge) {
            DDPatchDataFieldRef<Tvec> field_xyz_refs = {};
            scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                auto &field = pdat.get_field<Tvec>(0);
                field_xyz_refs.add_obj(p.id_patch, std::ref(field));
            });
            field_xyz_edge.set_refs(field_xyz_refs);
        }));
    shambase::get_check_ref(set_field_xyz).set_edges(field_xyz);

    auto set_field_axyz_ext = solvergraph.register_node(
        "set_field_axyz_ext",
        NodeSetEdge<FieldRefs<Tvec>>([&](FieldRefs<Tvec> &field_axyz_ext_edge) {
            DDPatchDataFieldRef<Tvec> field_axyz_ext_refs = {};
            scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                auto &field = pdat.get_field<Tvec>(iaxyz_ext);
                field_axyz_ext_refs.add_obj(p.id_patch, std::ref(field));
            });
            field_axyz_ext_edge.set_refs(field_axyz_ext_refs);
        }));
    shambase::get_check_ref(set_field_axyz_ext).set_edges(field_axyz_ext);

    auto set_sizes = solvergraph.register_node(
        "set_sizes", NodeSetEdge<Indexes<u32>>([&](Indexes<u32> &sizes) {
            sizes.indexes = {};
            scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                sizes.indexes.add_obj(p.id_patch, pdat.get_obj_cnt());
            });
        }));
    shambase::get_check_ref(set_sizes).set_edges(sizes);

    // one value per particle, set to zero
    auto reset_axyz_ext = solvergraph.register_node("reset_axyz_ext", SetFieldValue<Tvec>{1});
    shambase::get_check_ref(reset_axyz_ext).set_edges(sizes, field_axyz_ext);

    auto reset_axyz_ext_seq = solvergraph.register_node(
        "reset_axyz_ext_seq",
        OperationSequence(
            "Reset axyz_ext",
            {
                set_field_axyz_ext,
                set_sizes,
                reset_axyz_ext,
            }));

    auto set_has_ext_forces = register_constant_set<bool>(solvergraph, "has_ext_forces", [&]() {
        return !solver_config.ext_force_config.ext_forces.empty();
    });
    auto set_constant_G     = register_constant_set<Tscal>(solvergraph, "constant_G", [&]() {
        return solver_config.get_constant_G();
    });
    auto set_constant_c     = register_constant_set<Tscal>(solvergraph, "constant_c", [&]() {
        return solver_config.get_constant_c();
    });

    auto constant_G = solvergraph.get_edge_ptr<IDataEdge<Tscal>>("constant_G");
    auto constant_c = solvergraph.get_edge_ptr<IDataEdge<Tscal>>("constant_c");

    std::vector<std::shared_ptr<INode>> add_ext_forces_seq{};
    add_ext_forces_seq.push_back(set_field_xyz);
    add_ext_forces_seq.push_back(set_field_axyz_ext);
    add_ext_forces_seq.push_back(set_sizes);
    add_ext_forces_seq.push_back(set_constant_G);
    add_ext_forces_seq.push_back(set_constant_c);

    for (u32 i = 0; i < solver_config.ext_force_config.ext_forces.size(); i++) {

        auto &var_force = solver_config.ext_force_config.ext_forces[i];

        std::string prefix = sham::format("ext_force_{}_", i);

        if (EF_PointMass *ext_force = std::get_if<EF_PointMass>(&var_force.val)) {

            auto set_central_mass = register_constant_set<Tscal>(
                solvergraph, prefix + "central_mass", [cmass = ext_force->central_mass]() {
                    return cmass;
                });
            auto set_central_pos = register_constant_set<Tvec>(
                solvergraph, prefix + "central_pos", [cpos = ext_force->central_pos]() {
                    return cpos;
                });

            auto add_force_central_grav_potential = solvergraph.register_node(
                prefix + "add_force", common::modules::AddForceCentralGravPotential<Tvec>{});
            shambase::get_check_ref(add_force_central_grav_potential)
                .set_edges(
                    constant_G,
                    solvergraph.get_edge_ptr<IDataEdge<Tscal>>(prefix + "central_mass"),
                    solvergraph.get_edge_ptr<IDataEdge<Tvec>>(prefix + "central_pos"),
                    field_xyz,
                    sizes,
                    field_axyz_ext);

            add_ext_forces_seq.push_back(solvergraph.register_node(
                prefix + "seq",
                OperationSequence(
                    "Point mass",
                    {
                        set_central_pos,
                        set_central_mass,
                        add_force_central_grav_potential,
                    })));

        } else if (EF_PN_PW *ext_force = std::get_if<EF_PN_PW>(&var_force.val)) {

            auto set_central_mass = register_constant_set<Tscal>(
                solvergraph, prefix + "central_mass", [cmass = ext_force->central_mass]() {
                    return cmass;
                });
            auto set_central_pos = register_constant_set<Tvec>(
                solvergraph, prefix + "central_pos", [cpos = ext_force->central_pos]() {
                    return cpos;
                });

            auto add_force_paczynski_wiita = solvergraph.register_node(
                prefix + "add_force", common::modules::AddForcePaczynskiWiita<Tvec>{});
            shambase::get_check_ref(add_force_paczynski_wiita)
                .set_edges(
                    constant_G,
                    constant_c,
                    solvergraph.get_edge_ptr<IDataEdge<Tscal>>(prefix + "central_mass"),
                    solvergraph.get_edge_ptr<IDataEdge<Tvec>>(prefix + "central_pos"),
                    field_xyz,
                    sizes,
                    field_axyz_ext);

            add_ext_forces_seq.push_back(solvergraph.register_node(
                prefix + "seq",
                OperationSequence(
                    "Pseudo-Newtonian PW",
                    {
                        set_central_pos,
                        set_central_mass,
                        add_force_paczynski_wiita,
                    })));

        } else if (EF_LenseThirring *ext_force = std::get_if<EF_LenseThirring>(&var_force.val)) {

            auto set_central_mass = register_constant_set<Tscal>(
                solvergraph, prefix + "central_mass", [cmass = ext_force->central_mass]() {
                    return cmass;
                });
            auto set_central_pos = register_constant_set<Tvec>(
                solvergraph, prefix + "central_pos", [cpos = ext_force->central_pos]() {
                    return cpos;
                });

            auto add_force_central_grav_potential = solvergraph.register_node(
                prefix + "add_force", common::modules::AddForceCentralGravPotential<Tvec>{});
            shambase::get_check_ref(add_force_central_grav_potential)
                .set_edges(
                    constant_G,
                    solvergraph.get_edge_ptr<IDataEdge<Tscal>>(prefix + "central_mass"),
                    solvergraph.get_edge_ptr<IDataEdge<Tvec>>(prefix + "central_pos"),
                    field_xyz,
                    sizes,
                    field_axyz_ext);

            add_ext_forces_seq.push_back(solvergraph.register_node(
                prefix + "seq",
                OperationSequence(
                    "Point mass",
                    {
                        set_central_pos,
                        set_central_mass,
                        add_force_central_grav_potential,
                    })));

        } else if (
            EF_ShearingBoxForce *ext_force = std::get_if<EF_ShearingBoxForce>(&var_force.val)) {

            auto set_eta = register_constant_set<Tscal>(
                solvergraph, prefix + "eta", [eta = ext_force->eta]() {
                    return eta;
                });

            auto add_force_shearing_box_inertial_part = solvergraph.register_node(
                prefix + "add_force", common::modules::AddForceShearingBoxInertialPart<Tvec>{});
            shambase::get_check_ref(add_force_shearing_box_inertial_part)
                .set_edges(
                    solvergraph.get_edge_ptr<IDataEdge<Tscal>>(prefix + "eta"),
                    field_xyz,
                    sizes,
                    field_axyz_ext);

            add_ext_forces_seq.push_back(solvergraph.register_node(
                prefix + "seq",
                OperationSequence(
                    "Shearing box force",
                    {
                        set_eta,
                        add_force_shearing_box_inertial_part,
                    })));

        } else if (
            EF_VerticalDiscPotential *ext_force
            = std::get_if<EF_VerticalDiscPotential>(&var_force.val)) {

            auto set_central_mass = register_constant_set<Tscal>(
                solvergraph, prefix + "central_mass", [cmass = ext_force->central_mass]() {
                    return cmass;
                });
            auto set_R0
                = register_constant_set<Tscal>(solvergraph, prefix + "R0", [r = ext_force->R0]() {
                      return r; // no support for offset yet
                  });

            auto add_force_vertical_disc_potential = solvergraph.register_node(
                prefix + "add_force", common::modules::AddForceVerticalDiscPotential<Tvec>{});
            shambase::get_check_ref(add_force_vertical_disc_potential)
                .set_edges(
                    constant_G,
                    solvergraph.get_edge_ptr<IDataEdge<Tscal>>(prefix + "central_mass"),
                    solvergraph.get_edge_ptr<IDataEdge<Tscal>>(prefix + "R0"),
                    field_xyz,
                    sizes,
                    field_axyz_ext);

            add_ext_forces_seq.push_back(solvergraph.register_node(
                prefix + "seq",
                OperationSequence(
                    "Vertical disc potential",
                    {
                        set_R0,
                        set_central_mass,
                        add_force_vertical_disc_potential,
                    })));

        } else if (
            EF_VelocityDissipation *ext_force
            = std::get_if<EF_VelocityDissipation>(&var_force.val)) {

        } else {
            shambase::throw_unimplemented("this force is not handled, yet ...");
        }
    }

    // skipped when there are no external forces
    auto add_ext_forces_body = solvergraph.register_node(
        "add_ext_forces", OperationSequence("Add external forces", std::move(add_ext_forces_seq)));

    auto if_has_ext_forces = solvergraph.register_node(
        "if_has_ext_forces", OperationIf("if_has_ext_forces", add_ext_forces_body));
    shambase::get_check_ref(if_has_ext_forces)
        .set_edges(solvergraph.get_edge_ptr<IDataEdge<bool>>("has_ext_forces"));

    auto seq = solvergraph.register_node(
        "compute_ext_forces_indep_v",
        OperationSequence(
            "Compute external forces",
            {
                reset_axyz_ext_seq,
                // add the sink <-> SPH particles gravitational interaction, skipped when there
                // are no sinks (see Solver::init_sink_sph_forces_graph)
                storage.solver_graph.get_node_ptr_base("sink sph forces"),
                set_has_ext_forces,
                if_has_ext_forces,
            }));
    shambase::get_check_ref(seq).evaluate();
}

template<class Tvec, template<class> class SPHKernel>
void shammodels::sph::modules::ExternalForces<Tvec, SPHKernel>::add_ext_forces() {

    StackEntry stack_loc{};

    Tscal gpart_mass = solver_config.gpart_mass;

    using namespace shamrock;
    using namespace shamrock::patch;

    PatchDataLayerLayout &pdl = scheduler().pdl_old();

    const u32 iaxyz     = pdl.get_field_idx<Tvec>("axyz");
    const u32 ivxyz     = pdl.get_field_idx<Tvec>("vxyz");
    const u32 iaxyz_ext = pdl.get_field_idx<Tvec>("axyz_ext");

    std::shared_ptr<shamrock::solvergraph::INode> add_axyz_ext_seq;
    {
        // temporary solvergraph migration of axyz += axyz_ext

        auto field_axyz
            = shamrock::solvergraph::FieldRefs<Tvec>::make_shared("axyz", "\\mathbf{a}");
        auto field_axyz_ext = shamrock::solvergraph::FieldRefs<Tvec>::make_shared(
            "axyz_ext", "\\mathbf{a}_{\\rm ext}");
        auto sizes = shamrock::solvergraph::Indexes<u32>::make_shared("", "");

        shamrock::solvergraph::NodeSetEdge<shamrock::solvergraph::FieldRefs<Tvec>> set_field_axyz(
            [&](shamrock::solvergraph::FieldRefs<Tvec> &field_axyz_edge) {
                shamrock::solvergraph::DDPatchDataFieldRef<Tvec> field_axyz_refs = {};
                scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                    auto &field = pdat.get_field<Tvec>(iaxyz);
                    field_axyz_refs.add_obj(p.id_patch, std::ref(field));
                });
                field_axyz_edge.set_refs(field_axyz_refs);
            });
        set_field_axyz.set_edges(field_axyz);

        shamrock::solvergraph::NodeSetEdge<shamrock::solvergraph::FieldRefs<Tvec>>
            set_field_axyz_ext([&](shamrock::solvergraph::FieldRefs<Tvec> &field_axyz_ext_edge) {
                shamrock::solvergraph::DDPatchDataFieldRef<Tvec> field_axyz_ext_refs = {};
                scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                    auto &field = pdat.get_field<Tvec>(iaxyz_ext);
                    field_axyz_ext_refs.add_obj(p.id_patch, std::ref(field));
                });
                field_axyz_ext_edge.set_refs(field_axyz_ext_refs);
            });
        set_field_axyz_ext.set_edges(field_axyz_ext);

        shamrock::solvergraph::NodeSetEdge<shamrock::solvergraph::Indexes<u32>> set_sizes(
            [&](shamrock::solvergraph::Indexes<u32> &sizes) {
                sizes.indexes = {};
                scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                    sizes.indexes.add_obj(p.id_patch, pdat.get_obj_cnt());
                });
            });
        set_sizes.set_edges(sizes);

        // axyz <- axyz + axyz_ext
        shamrock::solvergraph::NodeXPY<Tvec> add_axyz_ext{1};
        add_axyz_ext.set_edges(sizes, field_axyz_ext, field_axyz);

        add_axyz_ext_seq = std::make_shared<shamrock::solvergraph::OperationSequence>(
            "Add axyz_ext to axyz",
            std::vector<std::shared_ptr<shamrock::solvergraph::INode>>{
                shambase::to_shared(std::move(set_field_axyz)),
                shambase::to_shared(std::move(set_field_axyz_ext)),
                shambase::to_shared(std::move(set_sizes)),
                shambase::to_shared(std::move(add_axyz_ext))});
    }

    using SolverConfigExtForce = typename Config::ExtForceConfig;
    using EF_PointMass         = typename SolverConfigExtForce::PointMass;
    using EF_PN_PW             = typename SolverConfigExtForce::PN_PW;
    using EF_LenseThirring     = typename SolverConfigExtForce::LenseThirring;

    using namespace shamrock::solvergraph;
    SolverGraph solver_graph{};

    auto set_has_ext_forces = register_constant_set<bool>(solver_graph, "has_ext_forces", [&]() {
        return !solver_config.ext_force_config.ext_forces.empty();
    });

    auto set_constant_G = register_constant_set<Tscal>(solver_graph, "constant_G", [&]() {
        return solver_config.get_constant_G();
    });
    auto set_constant_c = register_constant_set<Tscal>(solver_graph, "constant_c", [&]() {
        return solver_config.get_constant_c();
    });

    bool is_G_needed = false;
    bool is_c_needed = false;

    for (auto var_force : solver_config.ext_force_config.ext_forces) {
        if (EF_PointMass *ext_force = std::get_if<EF_PointMass>(&var_force.val)) {

        } else if (EF_PN_PW *ext_force = std::get_if<EF_PN_PW>(&var_force.val)) {
            is_G_needed = true;
            is_c_needed = true;
        } else if (EF_LenseThirring *ext_force = std::get_if<EF_LenseThirring>(&var_force.val)) {
            is_G_needed = true;
            is_c_needed = true;
        } else if (
            EF_ShearingBoxForce *ext_force = std::get_if<EF_ShearingBoxForce>(&var_force.val)) {
        } else if (
            EF_VerticalDiscPotential *ext_force
            = std::get_if<EF_VerticalDiscPotential>(&var_force.val)) {
        } else if (
            EF_VelocityDissipation *ext_force
            = std::get_if<EF_VelocityDissipation>(&var_force.val)) {
        } else {
            shambase::throw_unimplemented("this force is not handled, yet ...");
        }
    }

    std::vector<std::shared_ptr<shamrock::solvergraph::INode>> add_ext_forces_seq{};

    if (is_G_needed) {
        add_ext_forces_seq.push_back(set_constant_G);
    }
    if (is_c_needed) {
        add_ext_forces_seq.push_back(set_constant_c);
    }

    auto field_xyz   = solver_graph.register_edge("field_xyz", FieldRefs<Tvec>("", ""));
    auto field_vxyz  = solver_graph.register_edge("field_vxyz", FieldRefs<Tvec>("", ""));
    auto field_axyz  = solver_graph.register_edge("field_axyz", FieldRefs<Tvec>("", ""));
    auto field_sizes = solver_graph.register_edge("field_sizes", Indexes<u32>("", ""));

    auto set_field_xyz = solver_graph.register_node(
        "set_field_xyz", NodeSetEdge<FieldRefs<Tvec>>([&](FieldRefs<Tvec> &field_xyz_edge) {
            DDPatchDataFieldRef<Tvec> field_xyz_refs = {};
            scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                auto &field = pdat.get_field<Tvec>(0);
                field_xyz_refs.add_obj(p.id_patch, std::ref(field));
            });
            field_xyz_edge.set_refs(field_xyz_refs);
        }));
    shambase::get_check_ref(set_field_xyz).set_edges(field_xyz);

    auto set_field_vxyz = solver_graph.register_node(
        "set_field_vxyz", NodeSetEdge<FieldRefs<Tvec>>([&](FieldRefs<Tvec> &field_vxyz_edge) {
            DDPatchDataFieldRef<Tvec> field_vxyz_refs = {};
            scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                auto &field = pdat.get_field<Tvec>(ivxyz);
                field_vxyz_refs.add_obj(p.id_patch, std::ref(field));
            });
            field_vxyz_edge.set_refs(field_vxyz_refs);
        }));
    shambase::get_check_ref(set_field_vxyz).set_edges(field_vxyz);

    auto set_field_axyz = solver_graph.register_node(
        "set_field_axyz", NodeSetEdge<FieldRefs<Tvec>>([&](FieldRefs<Tvec> &field_axyz_edge) {
            DDPatchDataFieldRef<Tvec> field_axyz_refs = {};
            scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                auto &field = pdat.get_field<Tvec>(iaxyz);
                field_axyz_refs.add_obj(p.id_patch, std::ref(field));
            });
            field_axyz_edge.set_refs(field_axyz_refs);
        }));
    shambase::get_check_ref(set_field_axyz).set_edges(field_axyz);

    auto set_field_sizes = solver_graph.register_node(
        "set_field_sizes", NodeSetEdge<Indexes<u32>>([&](Indexes<u32> &sizes) {
            sizes.indexes = {};
            scheduler().for_each_patchdata_nonempty([&](const Patch p, PatchDataLayer &pdat) {
                sizes.indexes.add_obj(p.id_patch, pdat.get_obj_cnt());
            });
        }));
    shambase::get_check_ref(set_field_sizes).set_edges(field_sizes);

    add_ext_forces_seq.push_back(set_field_xyz);
    add_ext_forces_seq.push_back(set_field_vxyz);
    add_ext_forces_seq.push_back(set_field_axyz);
    add_ext_forces_seq.push_back(set_field_sizes);

    for (u32 i = 0; i < solver_config.ext_force_config.ext_forces.size(); i++) {

        auto &var_force = solver_config.ext_force_config.ext_forces[i];

        std::string prefix = sham::format("ext_force_{}_", i);

        if (EF_PointMass *ext_force = std::get_if<EF_PointMass>(&var_force.val)) {

        } else if (EF_PN_PW *ext_force = std::get_if<EF_PN_PW>(&var_force.val)) {

        } else if (EF_LenseThirring *ext_force = std::get_if<EF_LenseThirring>(&var_force.val)) {

            std::string prefix_cmass       = prefix + "cmass_";
            std::string prefix_central_pos = prefix + "central_pos_";
            std::string prefix_central_vel = prefix + "central_vel_";
            std::string prefix_a_spin      = prefix + "a_spin_";
            std::string prefix_dir_spin    = prefix + "dir_spin_";
            std::string prefix_lt          = prefix + "lt_";

            auto set_cmass = register_constant_set<Tscal>(solver_graph, prefix_cmass, [&]() {
                return ext_force->central_mass;
            });

            auto set_central_pos
                = register_constant_set<Tvec>(solver_graph, prefix_central_pos, [&]() {
                      return ext_force->central_pos;
                  });

            auto set_central_vel
                = register_constant_set<Tvec>(solver_graph, prefix_central_vel, [&]() {
                      return ext_force->central_vel;
                  });

            auto set_a_spin = register_constant_set<Tscal>(solver_graph, prefix_a_spin, [&]() {
                return ext_force->a_spin;
            });

            auto set_dir_spin = register_constant_set<Tvec>(solver_graph, prefix_dir_spin, [&]() {
                return ext_force->dir_spin;
            });

            auto add_force_lense_thirring = solver_graph.register_node(
                prefix_lt, shammodels::common::modules::AddForceLenseThirring<Tvec>());
            shambase::get_check_ref(add_force_lense_thirring)
                .set_edges(
                    solver_graph.get_edge_ptr<IDataEdge<Tscal>>("constant_G"),
                    solver_graph.get_edge_ptr<IDataEdge<Tscal>>("constant_c"),
                    solver_graph.get_edge_ptr<IDataEdge<Tscal>>(prefix_cmass),
                    solver_graph.get_edge_ptr<IDataEdge<Tvec>>(prefix_central_pos),
                    solver_graph.get_edge_ptr<IDataEdge<Tvec>>(prefix_central_vel),
                    solver_graph.get_edge_ptr<IDataEdge<Tscal>>(prefix_a_spin),
                    solver_graph.get_edge_ptr<IDataEdge<Tvec>>(prefix_dir_spin),
                    solver_graph.get_edge_ptr<IFieldSpan<Tvec>>("field_xyz"),
                    solver_graph.get_edge_ptr<IFieldSpan<Tvec>>("field_vxyz"),
                    solver_graph.get_edge_ptr<Indexes<u32>>("field_sizes"),
                    solver_graph.get_edge_ptr<IFieldSpan<Tvec>>("field_axyz"));

            add_ext_forces_seq.push_back(set_cmass);
            add_ext_forces_seq.push_back(set_central_pos);
            add_ext_forces_seq.push_back(set_a_spin);
            add_ext_forces_seq.push_back(set_dir_spin);
            // set_central_vel is intentionally not run: the external force's central object is
            // stationary, so central_vel stays null.
            add_ext_forces_seq.push_back(solver_graph.get_node_ptr_base(prefix_lt));

        } else if (
            EF_ShearingBoxForce *ext_force = std::get_if<EF_ShearingBoxForce>(&var_force.val)) {

            std::string prefix_Omega_0      = prefix + "Omega_0_";
            std::string prefix_q            = prefix + "q_";
            std::string prefix_shearing_box = prefix + "shearing_box_";

            auto set_Omega_0 = register_constant_set<Tscal>(solver_graph, prefix_Omega_0, [&]() {
                return ext_force->Omega_0;
            });

            auto set_q = register_constant_set<Tscal>(solver_graph, prefix_q, [&]() {
                return ext_force->q;
            });

            auto add_force_shearing_box_non_inertial = solver_graph.register_node(
                prefix_shearing_box,
                shammodels::common::modules::AddForceShearingBoxNonInertial<Tvec>());
            shambase::get_check_ref(add_force_shearing_box_non_inertial)
                .set_edges(
                    solver_graph.get_edge_ptr<IDataEdge<Tscal>>(prefix_Omega_0),
                    solver_graph.get_edge_ptr<IDataEdge<Tscal>>(prefix_q),
                    solver_graph.get_edge_ptr<IFieldSpan<Tvec>>("field_xyz"),
                    solver_graph.get_edge_ptr<IFieldSpan<Tvec>>("field_vxyz"),
                    solver_graph.get_edge_ptr<Indexes<u32>>("field_sizes"),
                    solver_graph.get_edge_ptr<IFieldSpan<Tvec>>("field_axyz"));

            add_ext_forces_seq.push_back(set_Omega_0);
            add_ext_forces_seq.push_back(set_q);
            add_ext_forces_seq.push_back(solver_graph.get_node_ptr_base(prefix_shearing_box));

        } else if (
            EF_VerticalDiscPotential *ext_force
            = std::get_if<EF_VerticalDiscPotential>(&var_force.val)) {
        } else if (
            EF_VelocityDissipation *ext_force
            = std::get_if<EF_VelocityDissipation>(&var_force.val)) {
            std::string prefix_eta                  = prefix + "eta_";
            std::string prefix_velocity_dissipation = prefix + "velocity_dissipation_";

            auto set_eta
                = register_constant_set<Tscal>(solver_graph, prefix_eta, [eta = ext_force->eta]() {
                      return eta;
                  });

            auto add_force_velocity_dissipation = solver_graph.register_node(
                prefix_velocity_dissipation,
                shammodels::common::modules::AddForceVelocityDissipation<Tvec>());
            shambase::get_check_ref(add_force_velocity_dissipation)
                .set_edges(
                    solver_graph.get_edge_ptr<IDataEdge<Tscal>>(prefix_eta),
                    solver_graph.get_edge_ptr<IFieldSpan<Tvec>>("field_vxyz"),
                    solver_graph.get_edge_ptr<Indexes<u32>>("field_sizes"),
                    solver_graph.get_edge_ptr<IFieldSpan<Tvec>>("field_axyz"));

            add_ext_forces_seq.push_back(set_eta);
            add_ext_forces_seq.push_back(
                solver_graph.get_node_ptr_base(prefix_velocity_dissipation));

        } else {
            shambase::throw_unimplemented("this force is not handled, yet ...");
        }
    }

    // skipped when there are no external forces
    auto add_ext_forces_body = solver_graph.register_node(
        "add_ext_forces", OperationSequence("Add external forces", std::move(add_ext_forces_seq)));

    auto if_has_ext_forces = solver_graph.register_node(
        "if_has_ext_forces", OperationIf("if_has_ext_forces", add_ext_forces_body));
    shambase::get_check_ref(if_has_ext_forces)
        .set_edges(solver_graph.get_edge_ptr<IDataEdge<bool>>("has_ext_forces"));

    OperationSequence seq(
        "External forces",
        {
            // axyz <- axyz + axyz_ext, must come before the velocity dependent forces which are
            // added directly to axyz
            add_axyz_ext_seq,
            set_has_ext_forces,
            if_has_ext_forces,
        });
    seq.evaluate();
}

using namespace shammath;
template class shammodels::sph::modules::ExternalForces<f64_3, M4>;
template class shammodels::sph::modules::ExternalForces<f64_3, M6>;
template class shammodels::sph::modules::ExternalForces<f64_3, M8>;

template class shammodels::sph::modules::ExternalForces<f64_3, C2>;
template class shammodels::sph::modules::ExternalForces<f64_3, C4>;
template class shammodels::sph::modules::ExternalForces<f64_3, C6>;
