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
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace {

    template<class T>
    sham::DeviceBuffer<T> to_device_buffer(const std::vector<T> &vec) {
        sham::DeviceBuffer<T> buf(vec.size(), shamsys::instance::get_compute_scheduler_ptr());
        buf.copy_from_stdvec(vec);
        return buf;
    }

    std::string read_file_bytes(const std::string &fname) {
        std::ifstream f(fname, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    }

    /// Append a 32 bits value in big endian, as expected in a binary legacy VTK file
    template<class T>
    void append_big_endian(std::string &out, T val) {
        static_assert(sizeof(T) == 4);
        u32 bits;
        std::memcpy(&bits, &val, sizeof(bits));
        for (i32 shift = 24; shift >= 0; shift -= 8) {
            out.push_back(static_cast<char>((bits >> shift) & 0xffu));
        }
    }

    void append_vec(std::string &out, f64 x, f64 y, f64 z) {
        append_big_endian(out, static_cast<f32>(x));
        append_big_endian(out, static_cast<f32>(y));
        append_big_endian(out, static_cast<f32>(z));
    }

    const std::string vtk_header
        = "# vtk DataFile Version 4.2\nvtk output\nBINARY\nDATASET UNSTRUCTURED_GRID";

} // namespace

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

    auto buf = to_device_buffer(pos);

    writer.write_points(buf, 5);

    writer.add_point_data_section();
    writer.add_field_data_section(2);

    std::vector<f32> field_1 = {0, 1, 2, 3, 4};
    std::vector<f32> field_2 = {11, 9, 7, 15, 20};

    auto buffield_1 = to_device_buffer(field_1);
    auto buffield_2 = to_device_buffer(field_2);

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

    auto buf  = to_device_buffer(pos);
    auto buf2 = to_device_buffer(pos2);

    writer.write_voxel_cells(buf, buf2, 5);

    writer.add_cell_data_section();
    writer.add_field_data_section(2);

    std::vector<f32> field_1 = {0, 1, 2, 3, 4};
    std::vector<f32> field_2 = {11, 9, 7, 15, 20};

    auto buffield_1 = to_device_buffer(field_1);
    auto buffield_2 = to_device_buffer(field_2);

    writer.write_field("field1", buffield_1, 5);
    writer.write_field("field2", buffield_2, 5);
}

NEW_TEST(Unittest, "vtk-write-file-content", 1) {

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

    auto buf   = to_device_buffer(pos);
    auto buf2  = to_device_buffer(pos2);
    auto buf_f = to_device_buffer(field_f);
    auto buf_u = to_device_buffer(field_u);

    // cells path
    {
        shamrock::LegacyVtkWriter writer("out-content-cells.vtk", true, shamrock::UnstructuredGrid);

        writer.write_voxel_cells(buf, buf2, 5);
        writer.add_cell_data_section();
        writer.add_field_data_section(3);
        writer.write_field("field_f", buf_f, 5);
        writer.write_field("field_u", buf_u, 5);
        writer.write_field("field_v", buf, 5);
    }

    std::string expected = vtk_header;

    expected += "\n\nPOINTS 40 float\n";
    for (u32 i = 0; i < 5; i++) {
        f64_3 a = pos[i];
        f64_3 b = pos2[i];
        append_vec(expected, a.x(), a.y(), a.z());
        append_vec(expected, b.x(), a.y(), a.z());
        append_vec(expected, a.x(), b.y(), a.z());
        append_vec(expected, b.x(), b.y(), a.z());
        append_vec(expected, a.x(), a.y(), b.z());
        append_vec(expected, b.x(), a.y(), b.z());
        append_vec(expected, a.x(), b.y(), b.z());
        append_vec(expected, b.x(), b.y(), b.z());
    }

    expected += "\n\nCELLS 5 45\n";
    for (i32 i = 0; i < 5; i++) {
        append_big_endian(expected, i32(8));
        for (i32 k = 0; k < 8; k++) {
            append_big_endian(expected, i32(i * 8 + k));
        }
    }

    expected += "\n\nCELL_TYPES 5\n";
    for (u32 i = 0; i < 5; i++) {
        append_big_endian(expected, i32(11)); // VTK_VOXEL
    }

    expected += "\n\nCELL_DATA 5\nFIELD FieldData 3";

    expected += "\nfield_f 1 5 float\n";
    for (f64 v : field_f) {
        append_big_endian(expected, static_cast<f32>(v));
    }

    expected += "\nfield_u 1 5 int\n";
    for (u32 v : field_u) {
        append_big_endian(expected, static_cast<i32>(v));
    }

    expected += "\nfield_v 3 5 float\n";
    for (f64_3 v : pos) {
        append_vec(expected, v.x(), v.y(), v.z());
    }

    REQUIRE(read_file_bytes("out-content-cells.vtk") == expected);

    // points path
    {
        shamrock::LegacyVtkWriter writer("out-content-pts.vtk", true, shamrock::UnstructuredGrid);
        writer.write_points(buf, 5);
    }

    std::string expected_pts = vtk_header + "\n\nPOINTS 5 float\n";
    for (f64_3 v : pos) {
        append_vec(expected_pts, v.x(), v.y(), v.z());
    }

    REQUIRE(read_file_bytes("out-content-pts.vtk") == expected_pts);
}
