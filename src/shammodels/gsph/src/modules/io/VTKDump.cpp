// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file VTKDump.cpp
 * @author Guo Yansong (guo.yansong.ngy@gmail.com)
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr) --no git blame--
 * @brief VTK dump implementation for GSPH solver
 */

#include "shammodels/gsph/modules/io/VTKDump.hpp"
#include "shammodels/common/io/VTKDumpUtils.hpp"
#include "shammodels/gsph/config/FieldNames.hpp"
#include "shamrock/io/LegacyVtkWriter.hpp"

using shammodels::common::io::vtk_dump_add_patch_id;
using shammodels::common::io::vtk_dump_add_worldrank;

namespace {

    template<class Tvec>
    shamrock::LegacyVtkWriter start_dump(PatchScheduler &sched, std::string dump_name) {
        StackEntry stack_loc{};
        shamrock::LegacyVtkWriter writer(dump_name, true, shamrock::UnstructuredGrid);

        using namespace shamrock::patch;

        u64 num_obj = sched.get_rank_count();

        shamlog_debug_mpi_ln("gsph::vtk", "rank count =", num_obj);

        const u32 ixyz = sched.pdl_old().get_field_idx<Tvec>(shammodels::gsph::names::common::xyz);
        sham::DeviceBuffer<Tvec> pos = sched.rankgather_field<Tvec>(ixyz);

        writer.write_points(pos, num_obj);

        return writer;
    }

    template<class T>
    void vtk_dump_add_field(
        PatchScheduler &sched,
        shamrock::LegacyVtkWriter &writer,
        u32 field_idx,
        std::string field_dump_name) {
        StackEntry stack_loc{};

        using namespace shamrock::patch;
        u64 num_obj = sched.get_rank_count();

        sham::DeviceBuffer<T> field_vals = sched.rankgather_field<T>(field_idx);

        writer.write_field(field_dump_name, field_vals, num_obj);
    }

} // anonymous namespace

namespace shammodels::gsph::modules {

    template<class Tvec, template<class> class SPHKernel>
    void VTKDump<Tvec, SPHKernel>::do_dump(std::string filename, bool add_patch_world_id) {

        StackEntry stack_loc{};

        using namespace shamrock;
        using namespace shamrock::patch;

        using namespace gsph::names;

        PatchDataLayerLayout &pdl = scheduler().pdl_old();
        const u32 ivxyz           = pdl.get_field_idx<Tvec>(gsph::names::newtonian::vxyz);
        const u32 iaxyz           = pdl.get_field_idx<Tvec>(gsph::names::newtonian::axyz);
        const u32 ihpart          = pdl.get_field_idx<Tscal>(gsph::names::common::hpart);

        // Thermodynamic fields from patchdata (computed during timestep, persistent across
        // restarts)
        const u32 idensity    = pdl.get_field_idx<Tscal>(gsph::names::newtonian::density);
        const u32 ipressure   = pdl.get_field_idx<Tscal>(gsph::names::newtonian::pressure);
        const u32 isoundspeed = pdl.get_field_idx<Tscal>(gsph::names::newtonian::soundspeed);

        // Check for optional internal energy field
        const bool has_uint = solver_config.has_field_uint();
        const u32 iuint     = has_uint ? pdl.get_field_idx<Tscal>(gsph::names::newtonian::uint) : 0;

        shamrock::LegacyVtkWriter writer = start_dump<Tvec>(scheduler(), filename);
        writer.add_point_data_section();

        // Count fields to write
        u32 fnum = 0;
        if (add_patch_world_id) {
            fnum += 2; // patchid and world_rank
        }
        fnum++; // h
        fnum++; // v
        fnum++; // a
        fnum++; // rho
        fnum++; // P
        fnum++; // cs

        if (has_uint) {
            fnum++; // u
        }

        writer.add_field_data_section(fnum);

        if (add_patch_world_id) {
            vtk_dump_add_patch_id(scheduler(), writer);
            vtk_dump_add_worldrank(scheduler(), writer);
        }

        vtk_dump_add_field<Tscal>(scheduler(), writer, ihpart, "h");
        vtk_dump_add_field<Tvec>(scheduler(), writer, ivxyz, "v");
        vtk_dump_add_field<Tvec>(scheduler(), writer, iaxyz, "a");

        if (has_uint) {
            vtk_dump_add_field<Tscal>(scheduler(), writer, iuint, "u");
        }

        // Read precomputed thermodynamic fields from patchdata
        vtk_dump_add_field<Tscal>(scheduler(), writer, idensity, "rho");
        vtk_dump_add_field<Tscal>(scheduler(), writer, ipressure, "P");
        vtk_dump_add_field<Tscal>(scheduler(), writer, isoundspeed, "cs");
    }

} // namespace shammodels::gsph::modules

// Explicit template instantiations
using namespace shammath;

template class shammodels::gsph::modules::VTKDump<f64_3, M4>;
template class shammodels::gsph::modules::VTKDump<f64_3, M6>;
template class shammodels::gsph::modules::VTKDump<f64_3, M8>;

template class shammodels::gsph::modules::VTKDump<f64_3, C2>;
template class shammodels::gsph::modules::VTKDump<f64_3, C4>;
template class shammodels::gsph::modules::VTKDump<f64_3, C6>;
