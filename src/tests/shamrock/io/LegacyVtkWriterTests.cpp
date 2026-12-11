// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shambackends/DeviceBuffer.hpp"
#include "shamrock/io/LegacyVtkWriter.hpp"
#include "shamsys/NodeInstance.hpp"
#include "shamtest/shamtest.hpp"
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

NEW_TEST(Unittest, "vtk-write-parts", -1) {

    shamrock::LegacyVtkWriter writer("out-parts.vtk", true, shamrock::UnstructuredGrid);

    f32 offset = shamcomm::world_rank() * shamcomm::world_size();

    std::vector<f32_3> pos = {
        f32_3{0 + offset, 0 + offset, 0 + offset},
        f32_3{1 + offset, 0 + offset, 0 + offset},
        f32_3{0 + offset, 1 + offset, 0 + offset},
        f32_3{0 + offset, 0 + offset, 1 + offset},
        f32_3{1 + offset, 1 + offset, 0 + offset},
    };

    sycl::buffer<f32_3> buf(pos.data(), pos.size());

    writer.write_points(buf, 5);

    writer.add_point_data_section();
    writer.add_field_data_section(2);

    std::vector<f32> field_1 = {0, 1, 2, 3, 4};
    std::vector<f32> field_2 = {11, 9, 7, 15, 20};

    sycl::buffer<f32> buffield_1(field_1.data(), field_1.size());
    sycl::buffer<f32> buffield_2(field_2.data(), field_2.size());

    writer.write_field("field1", buffield_1, 5);
    writer.write_field("field2", buffield_2, 5);
}

NEW_TEST(Unittest, "vtk-write-cells", -1) {

    shamrock::LegacyVtkWriter writer("out-cell.vtk", true, shamrock::UnstructuredGrid);

    f32 offset = shamcomm::world_rank() * shamcomm::world_size();

    std::vector<f32_3> pos = {
        f32_3{0 + offset, 0 + offset, 0 + offset},
        f32_3{1 + offset, 0 + offset, 0 + offset},
        f32_3{0 + offset, 1 + offset, 0 + offset},
        f32_3{0 + offset, 0 + offset, 1 + offset},
        f32_3{1 + offset, 1 + offset, 0 + offset},
    };

    std::vector<f32_3> pos2 = {
        f32_3{1 + offset, 1 + offset, 1 + offset},
        f32_3{2 + offset, 1 + offset, 1 + offset},
        f32_3{1 + offset, 2 + offset, 1 + offset},
        f32_3{1 + offset, 1 + offset, 2 + offset},
        f32_3{2 + offset, 2 + offset, 1 + offset},
    };

    sycl::buffer<f32_3> buf(pos.data(), pos.size());
    sycl::buffer<f32_3> buf2(pos2.data(), pos2.size());

    writer.write_voxel_cells(buf, buf2, 5);

    writer.add_cell_data_section();
    writer.add_field_data_section(2);

    std::vector<f32> field_1 = {0, 1, 2, 3, 4};
    std::vector<f32> field_2 = {11, 9, 7, 15, 20};

    sycl::buffer<f32> buffield_1(field_1.data(), field_1.size());
    sycl::buffer<f32> buffield_2(field_2.data(), field_2.size());

    writer.write_field("field1", buffield_1, 5);
    writer.write_field("field2", buffield_2, 5);
}

namespace {
    std::string read_file_bytes(const std::string &fname) {
        std::ifstream f(fname, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }
} // namespace

NEW_TEST(Unittest, "vtk-write-devicebuffer-matches-sycl", 1) {

    auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

    std::vector<f64_3> pos = {
        f64_3{0.1, 0, 0},
        f64_3{1, 0.2, 0},
        f64_3{0, 1, 0.3},
        f64_3{0, 0, 1},
        f64_3{1, 1, 0},
    };
    std::vector<f64_3> pos2 = {
        f64_3{1, 1, 1},
        f64_3{2, 1, 1},
        f64_3{1, 2, 1},
        f64_3{1, 1, 2},
        f64_3{2, 2, 1.5},
    };
    std::vector<f64> field_f = {0.5, 1, 2, 3, 4};
    std::vector<u32> field_u = {11, 9, 7, 15, 20};

    // reference file through the sycl::buffer overloads
    {
        shamrock::LegacyVtkWriter writer("out-ref-sycl.vtk", true, shamrock::UnstructuredGrid);

        sycl::buffer<f64_3> buf(pos.data(), pos.size());
        sycl::buffer<f64_3> buf2(pos2.data(), pos2.size());
        sycl::buffer<f64> buf_f(field_f.data(), field_f.size());
        sycl::buffer<u32> buf_u(field_u.data(), field_u.size());

        writer.write_voxel_cells(buf, buf2, 5);
        writer.add_cell_data_section();
        writer.add_field_data_section(3);
        writer.write_field("field_f", buf_f, 5);
        writer.write_field("field_u", buf_u, 5);
        writer.write_field("field_v", buf, 5);
    }

    // same content through the sham::DeviceBuffer overloads
    {
        shamrock::LegacyVtkWriter writer("out-ref-devbuf.vtk", true, shamrock::UnstructuredGrid);

        sham::DeviceBuffer<f64_3> buf(pos.size(), dev_sched);
        sham::DeviceBuffer<f64_3> buf2(pos2.size(), dev_sched);
        sham::DeviceBuffer<f64> buf_f(field_f.size(), dev_sched);
        sham::DeviceBuffer<u32> buf_u(field_u.size(), dev_sched);
        buf.copy_from_stdvec(pos);
        buf2.copy_from_stdvec(pos2);
        buf_f.copy_from_stdvec(field_f);
        buf_u.copy_from_stdvec(field_u);

        writer.write_voxel_cells(buf, buf2, 5);
        writer.add_cell_data_section();
        writer.add_field_data_section(3);
        writer.write_field("field_f", buf_f, 5);
        writer.write_field("field_u", buf_u, 5);
        writer.write_field("field_v", buf, 5);
    }

    std::string ref    = read_file_bytes("out-ref-sycl.vtk");
    std::string devbuf = read_file_bytes("out-ref-devbuf.vtk");

    REQUIRE(ref.size() > 0);
    REQUIRE(ref == devbuf);

    // points path, with the sycl::buffer reference
    {
        shamrock::LegacyVtkWriter writer("out-ref-sycl-pts.vtk", true, shamrock::UnstructuredGrid);
        sycl::buffer<f64_3> buf(pos.data(), pos.size());
        writer.write_points(buf, 5);
    }
    {
        shamrock::LegacyVtkWriter writer(
            "out-ref-devbuf-pts.vtk", true, shamrock::UnstructuredGrid);
        sham::DeviceBuffer<f64_3> buf(pos.size(), dev_sched);
        buf.copy_from_stdvec(pos);
        writer.write_points(buf, 5);
    }

    std::string ref_pts    = read_file_bytes("out-ref-sycl-pts.vtk");
    std::string devbuf_pts = read_file_bytes("out-ref-devbuf-pts.vtk");

    REQUIRE(ref_pts.size() > 0);
    REQUIRE(ref_pts == devbuf_pts);
}
