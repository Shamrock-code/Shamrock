// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

/**
 * @file pyCommonUtils.cpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief
 */

#include "shambase/DistributedData.hpp"
#include "shamalgs/primitives/compute_histogram.hpp"
#include "shamalgs/primitives/upper_bound.hpp"
#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/MemPerfInfos.hpp"
#include "shambackends/kernel_call.hpp"
#include "shambindings/pybind11_stl.hpp"
#include "shambindings/pybindaliases.hpp"
#include "shambindings/pytypealias.hpp"
#include "shamcomm/logs.hpp"
#include "shammodels/common/config/enum_MHDDensityWeighting.hpp"
#include "shammodels/common/config/enum_NeighCacheStrategy.hpp"
#include "shammodels/common/config/enum_TensileCorrection.hpp"
#include "shamrock/solvergraph/Field.hpp"
#include "shamsys/NodeInstance.hpp"
#include <pybind11/cast.h>
#include <pybind11/complex.h>
#include <shambackends/sycl.hpp>
#include <vector>

// Define the operator += for sham::DeviceBuffer, implementation to be done later.
namespace sham {
    template<typename T>
    DeviceBuffer<T> &operator+=(DeviceBuffer<T> &lhs, const DeviceBuffer<T> &rhs) {
        sham::kernel_call(
            rhs.get_queue(),
            sham::MultiRef{rhs},
            sham::MultiRef{lhs},
            lhs.get_size(),
            [](u32 n, const T *rhs, T *lhs) {
                lhs[n] += rhs[n];
            });
        return lhs;
    }

    template<typename T>
    DeviceBuffer<T> &operator/=(DeviceBuffer<T> &lhs, const DeviceBuffer<T> &rhs) {
        sham::kernel_call(
            rhs.get_queue(),
            sham::MultiRef{rhs},
            sham::MultiRef{lhs},
            lhs.get_size(),
            [](u32 n, const T *rhs, T *lhs) {
                auto r = rhs[n];
                if (r != 0) {
                    lhs[n] /= r;
                } else {
                    lhs[n] = std::numeric_limits<f64>::quiet_NaN();
                }
            });
        return lhs;
    }

} // namespace sham

ON_PYTHON_INIT {
    auto &m = root_module;

    py::enum_<shammodels::NeighCacheStrategy>(
        m,
        "NeighCacheStrategy",
        R"==(
    Strategy used to build the neighbours cache out of the tree traversal.

    Usage
    -----
    >>> from shamrock import NeighCacheStrategy
    >>> cfg.set_neigh_cache_strategy(NeighCacheStrategy.SingleStage)
)==")
        .value(
            "SingleStage",
            shammodels::NeighCacheStrategy::SingleStage,
            R"==(
    Single tree traversal per particle.

    Each particle walks the tree itself and writes its neighbours straight to the
    cache. Prefer this one when the tree ends up with giant leaves, as on a chaotic
    disc: there the leaf bounding boxes grow so large that the two stage search makes
    each particle scan far more candidates than it keeps.
)==")
        .value(
            "TwoStage",
            shammodels::NeighCacheStrategy::TwoStage,
            R"==(
    Two stage neighbours search (see the shamrock paper). This is the default.

    A first pass walks the tree once per leaf to build a leaf to leaf neighbour map,
    then each particle only scans the particles held by its own leaf's neighbour
    leaves. This is usually the faster of the two, since the tree traversal is paid
    once per leaf instead of once per particle.
)==")
        .value(
            "SingleStageSharedOffload",
            shammodels::NeighCacheStrategy::SingleStageSharedOffload,
            R"==(
    Single tree traversal per particle, shared memory offload variant.

    Same algorithm as SingleStage, but the tree traversal stack is placed in a
    work-group local memory allocation (one private slice per work-item) instead of a
    per-work-item std::array, and the kernel is launched over nd_range work-groups.
)==")
        .value(
            "TwoStageSharedOffload",
            shammodels::NeighCacheStrategy::TwoStageSharedOffload,
            R"==(
    Two stage neighbours search, shared memory offload variant.

    Same algorithm as TwoStage, but every tree traversal stack (leaf to leaf search
    and particle parent-leaf search) is placed in work-group local memory instead of a
    per-work-item std::array.
)==");

    py::enum_<shammodels::TensileCorrection>(
        m,
        "TensileCorrection",
        R"==(
    Prefactor of the tensile instability correction -Bhat (div B) in the SPMHD momentum
    equation.

    Usage
    -----
    >>> from shamrock import TensileCorrection
    >>> cfg.set_IdealMHD(sigma_mhd=1, tensile_corr=TensileCorrection.PhantomBetaSwitch)
)==")
        .value(
            "Borve",
            shammodels::TensileCorrection::Borve,
            R"==(
    Bhat = B/2 regardless of the plasma beta (Borve et al. 2004). This is the default.
)==")
        .value(
            "PhantomBetaSwitch",
            shammodels::TensileCorrection::PhantomBetaSwitch,
            R"==(
    Bhat = f(beta) B, with f = 1 for beta < 2, (10 - beta)/8 for 2 <= beta < 10 and 0
    otherwise (Price et al. 2018, Phantom paper, eq. 178).
)==");

    py::enum_<shammodels::MHDDensityWeighting>(
        m,
        "MHDDensityWeighting",
        R"==(
    Density weighting xi of the SPH gradient operators used by the magnetic terms (magnetic
    tension, tensile correction, induction, divergence cleaning, artificial resistivity and
    div B). The gas and magnetic pressure always use the standard weighting.
    See Narvaez Coral, Tricco & Lapeyre (2026), sec. II.3.

    Usage
    -----
    >>> from shamrock import MHDDensityWeighting
    >>> cfg.set_IdealMHD(sigma_mhd=1, density_weighting=MHDDensityWeighting.Geometric)
)==")
        .value(
            "Standard",
            shammodels::MHDDensityWeighting::Standard,
            R"==(
    xi = rho, the pair terms are weighted by 1/rho_a^2 and 1/rho_b^2 (standard SPMHD). This is
    the default.
)==")
        .value(
            "Geometric",
            shammodels::MHDDensityWeighting::Geometric,
            R"==(
    xi = 1, the pair terms are weighted by 1/(rho_a rho_b) (geometric mean of the densities).
    Much less dissipative across steep density gradients (e.g. disc atmospheres). Ideal MHD only.
)==");

    m.def(
        "compute_histogram",
        [](std::vector<f64> bin_edges,
           shamrock::solvergraph::Field<f64> &x_field,
           shamrock::solvergraph::Field<f64> &y_field,
           bool do_average) -> std::vector<f64> {
            auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

            u32 nx = bin_edges.size() - 1;
            std::vector<f64> bin_edge_inf(nx);
            std::vector<f64> bin_edge_sup(nx);

            for (size_t i = 0; i < nx; i++) {
                bin_edge_inf[i] = bin_edges[i];
                bin_edge_sup[i] = bin_edges[i + 1];
            }

            sham::DeviceBuffer<f64> ret(bin_edge_inf.size(), dev_sched);
            ret.fill(0);

            sham::DeviceBuffer<f64> bin_inf(bin_edge_inf.size(), dev_sched);
            sham::DeviceBuffer<f64> bin_sup(bin_edge_inf.size(), dev_sched);
            bin_inf.copy_from_stdvec(bin_edge_inf);
            bin_sup.copy_from_stdvec(bin_edge_sup);

            shambase::DistributedData<u32> obj_cnts = x_field.get_obj_cnts();

            obj_cnts.for_each([&](u64 id_patch, const unsigned int &obj_cnt) {
                ret += shamalgs::primitives::compute_histogram<f64>(
                    dev_sched,
                    bin_inf,
                    bin_sup,
                    obj_cnt,
                    [](const f64 &bin_edge_inf,
                       const f64 &bin_edge_sup,
                       const f64 &x_val,
                       const f64 &y_val,
                       bool &has_value) {
                        has_value = x_val >= bin_edge_inf && x_val < bin_edge_sup;
                        return has_value ? y_val : 0;
                    },
                    x_field.get_buf(id_patch),
                    y_field.get_buf(id_patch));
            });

            shamalgs::collective::reduce_buffer_in_place_sum(ret, MPI_COMM_WORLD);

            if (do_average) {

                sham::DeviceBuffer<f64> norm(bin_edge_inf.size(), dev_sched);
                norm.fill(0);

                obj_cnts.for_each([&](u64 id_patch, const unsigned int &obj_cnt) {
                    sham::DeviceBuffer<f64> unit_buf(obj_cnt, dev_sched);
                    unit_buf.fill(1);

                    norm += shamalgs::primitives::compute_histogram<f64>(
                        dev_sched,
                        bin_inf,
                        bin_sup,
                        obj_cnt,
                        [](const f64 &bin_edge_inf,
                           const f64 &bin_edge_sup,
                           const f64 &x_val,
                           const f64 &y_val,
                           bool &has_value) {
                            has_value = x_val >= bin_edge_inf && x_val < bin_edge_sup;
                            return has_value ? y_val : 0;
                        },
                        x_field.get_buf(id_patch),
                        unit_buf);
                });

                shamalgs::collective::reduce_buffer_in_place_sum(norm, MPI_COMM_WORLD);

                ret /= norm;
            }

            return ret.copy_to_stdvec();
        },
        py::kw_only{},
        py::arg("bin_edges"),
        py::arg("x_field"),
        py::arg("y_field"),
        py::arg("do_average") = false);

    m.def(
        "compute_histogram_convolve_x",
        [](std::vector<f64> bin_edges,
           shamrock::solvergraph::Field<f64> &x_field,
           shamrock::solvergraph::Field<f64> &y_field,
           shamrock::solvergraph::Field<f64> &size_field,
           bool do_average) -> std::vector<f64> {
            auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

            u32 nx = bin_edges.size() - 1;
            std::vector<f64> bin_edge_inf(nx);
            std::vector<f64> bin_edge_sup(nx);

            for (size_t i = 0; i < nx; i++) {
                bin_edge_inf[i] = bin_edges[i];
                bin_edge_sup[i] = bin_edges[i + 1];
            }

            sham::DeviceBuffer<f64> ret(bin_edge_inf.size(), dev_sched);
            ret.fill(0);

            sham::DeviceBuffer<f64> bin_inf(bin_edge_inf.size(), dev_sched);
            sham::DeviceBuffer<f64> bin_sup(bin_edge_inf.size(), dev_sched);
            bin_inf.copy_from_stdvec(bin_edge_inf);
            bin_sup.copy_from_stdvec(bin_edge_sup);

            shambase::DistributedData<u32> obj_cnts = x_field.get_obj_cnts();

            obj_cnts.for_each([&](u64 id_patch, const unsigned int &obj_cnt) {
                ret += shamalgs::primitives::compute_histogram<f64>(
                    dev_sched,
                    bin_inf,
                    bin_sup,
                    obj_cnt,
                    [](const f64 &bin_edge_inf,
                       const f64 &bin_edge_sup,
                       const f64 &x_val,
                       const f64 &y_val,
                       const f64 &size_val,
                       bool &has_value) {
                        has_value
                            = x_val >= bin_edge_inf - size_val && x_val < bin_edge_sup + size_val;
                        return has_value ? y_val : 0;
                    },
                    x_field.get_buf(id_patch),
                    y_field.get_buf(id_patch),
                    size_field.get_buf(id_patch));
            });

            shamalgs::collective::reduce_buffer_in_place_sum(ret, MPI_COMM_WORLD);

            if (do_average) {

                sham::DeviceBuffer<f64> norm(bin_edge_inf.size(), dev_sched);
                norm.fill(0);

                obj_cnts.for_each([&](u64 id_patch, const unsigned int &obj_cnt) {
                    sham::DeviceBuffer<f64> unit_buf(obj_cnt, dev_sched);
                    unit_buf.fill(1);

                    norm += shamalgs::primitives::compute_histogram<f64>(
                        dev_sched,
                        bin_inf,
                        bin_sup,
                        obj_cnt,
                        [](const f64 &bin_edge_inf,
                           const f64 &bin_edge_sup,
                           const f64 &x_val,
                           const f64 &y_val,
                           const f64 &size_val,
                           bool &has_value) {
                            has_value = x_val >= bin_edge_inf - size_val
                                        && x_val < bin_edge_sup + size_val;
                            return has_value ? y_val : 0;
                        },
                        x_field.get_buf(id_patch),
                        unit_buf,
                        size_field.get_buf(id_patch));
                });

                shamalgs::collective::reduce_buffer_in_place_sum(norm, MPI_COMM_WORLD);

                ret /= norm;
            }

            return ret.copy_to_stdvec();
        },
        py::kw_only{},
        py::arg("bin_edges"),
        py::arg("x_field"),
        py::arg("y_field"),
        py::arg("size_field"),
        py::arg("do_average") = false);

    m.def(
        "compute_histogram_2d",
        [](std::vector<f64> bin_edges_x,
           std::vector<f64> bin_edges_y,
           shamrock::solvergraph::Field<f64> &x_field,
           shamrock::solvergraph::Field<f64> &y_field) -> std::vector<u64> {
            auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

            u32 nx = bin_edges_x.size() - 1;
            u32 ny = bin_edges_y.size() - 1;

            sham::DeviceBuffer<u64> ret(nx * ny, dev_sched);
            ret.fill(0);

            shambase::DistributedData<u32> obj_cnts = x_field.get_obj_cnts();

            sham::DeviceBuffer<f64> binsx(bin_edges_x.size(), dev_sched);
            sham::DeviceBuffer<f64> binsy(bin_edges_y.size(), dev_sched);
            binsx.copy_from_stdvec(bin_edges_x);
            binsy.copy_from_stdvec(bin_edges_y);

            obj_cnts.for_each([&](u64 id_patch, const unsigned int &obj_cnt) {
                sham::kernel_call(
                    dev_sched->get_queue(),
                    sham::MultiRef{
                        binsx, binsy, x_field.get_buf(id_patch), y_field.get_buf(id_patch)},
                    sham::MultiRef{ret},
                    obj_cnt,
                    [nx, ny](
                        u32 id,
                        const f64 *__restrict x_bins,
                        const f64 *__restrict y_bins,
                        const f64 *__restrict x_field,
                        const f64 *__restrict y_field,
                        u64 *__restrict pic) {
                        auto get_pic_coord = [&](u32 ix, u32 iy) {
                            return ix + iy * nx;
                        };

                        f64 x_val = x_field[id];
                        f64 y_val = y_field[id];

                        bool is_in_x_range = x_bins[0] <= x_val && x_val <= x_bins[nx];
                        bool is_in_y_range = y_bins[0] <= y_val && y_val <= y_bins[ny];

                        if (!(is_in_x_range && is_in_y_range)) {
                            return;
                        }

                        u32 ix = shamalgs::primitives::binary_search_upper_bound(
                            x_bins, 0, nx + 1, x_val);
                        u32 iy = shamalgs::primitives::binary_search_upper_bound(
                            y_bins, 0, ny + 1, y_val);

                        if (ix >= nx || iy >= ny) {
                            return;
                        }

                        using atomic_ref_T = sycl::atomic_ref<
                            u64,
                            sycl::memory_order_relaxed,
                            sycl::memory_scope_device,
                            sycl::access::address_space::global_space>;

                        atomic_ref_T pic_ref(pic[get_pic_coord(ix, iy)]);
                        pic_ref++;
                    });
            });

            shamalgs::collective::reduce_buffer_in_place_sum(ret, MPI_COMM_WORLD);

            return ret.copy_to_stdvec();
        },
        py::kw_only{},
        py::arg("bin_edges_x"),
        py::arg("bin_edges_y"),
        py::arg("x_field"),
        py::arg("y_field"));
}
