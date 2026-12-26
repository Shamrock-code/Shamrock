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
 * @file SerialPatchTree.hpp
 * @author Thomas Applencourt (tapplencourt@anl.gov)
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

//%Impl status : Should rewrite

#include "shambase/memory.hpp"
#include "shambase/stacktrace.hpp"
#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/kernel_call.hpp"
#include "shamrock/patch/PatchField.hpp"
#include "shamrock/scheduler/PatchScheduler.hpp"
#include "shamrock/scheduler/PatchTree.hpp"
#include "shamsys/legacy/log.hpp"
#include "shamsys/legacy/sycl_handler.hpp"
#include <array>
#include <tuple>
#include <vector>

template<class fp_prec_vec>
class SerialPatchTree {
    public:
    using PtNode = shamrock::scheduler::SerialPatchNode<fp_prec_vec>;

    using PatchTree = shamrock::scheduler::PatchTree;

    // TODO use unique pointer instead
    u32 root_count = 0;
    std::unique_ptr<sycl::buffer<PtNode>> serial_tree_buf;
    std::unique_ptr<sycl::buffer<u64>> linked_patch_ids_buf;

    inline void attach_buf() {
        if (bool(serial_tree_buf))
            throw shambase::make_except_with_loc<std::runtime_error>(
                "serial_tree_buf is already allocated");
        if (bool(linked_patch_ids_buf))
            throw shambase::make_except_with_loc<std::runtime_error>(
                "linked_patch_ids_buf is already allocated");

        serial_tree_buf
            = std::make_unique<sycl::buffer<PtNode>>(serial_tree.data(), serial_tree.size());
        linked_patch_ids_buf
            = std::make_unique<sycl::buffer<u64>>(linked_patch_ids.data(), linked_patch_ids.size());
    }

    inline void detach_buf() {
        if (!bool(serial_tree_buf))
            throw shambase::make_except_with_loc<std::runtime_error>(
                "serial_tree_buf wasn't allocated");
        if (!bool(linked_patch_ids_buf))
            throw shambase::make_except_with_loc<std::runtime_error>(
                "linked_patch_ids_buf wasn't allocated");

        serial_tree_buf.reset();
        linked_patch_ids_buf.reset();
    }

    private:
    u32 level_count = 0;

    std::vector<PtNode> serial_tree;
    std::vector<u64> linked_patch_ids;
    std::vector<u64> roots_ids;

    void build_from_patch_tree(
        PatchTree &ptree, const shamrock::patch::PatchCoordTransform<fp_prec_vec> box_transform);

    public:
    inline void print_status() {
        if (shamcomm::world_rank() == 0) {
            for (PtNode n : serial_tree) {
                logger::raw_ln(
                    n.box_min,
                    n.box_max,
                    "[",
                    n.childs_id[0],
                    n.childs_id[1],
                    n.childs_id[2],
                    n.childs_id[3],
                    n.childs_id[4],
                    n.childs_id[5],
                    n.childs_id[6],
                    n.childs_id[7],
                    "]");
            }
        }
    }

    inline SerialPatchTree(
        PatchTree &ptree, const shamrock::patch::PatchCoordTransform<fp_prec_vec> box_transform) {
        StackEntry stack_loc{};
        build_from_patch_tree(ptree, box_transform);
    }

    template<class Acc1, class Acc2>
    inline void host_for_each_leafs_internal(
        std::function<bool(u64, PtNode pnode)> interact_cd,
        std::function<void(u64, PtNode)> found_case,
        Acc1 &&tree,
        Acc2 &&lpid) {

        std::stack<u64> id_stack;

        for (u64 root : roots_ids) {
            id_stack.push(root);
        }

        while (!id_stack.empty()) {
            u64 cur_id = id_stack.top();
            id_stack.pop();
            PtNode cur_p = tree[cur_id];

            bool interact = interact_cd(cur_id, cur_p);

            if (interact) {
                u64 linked_id = lpid[cur_id];
                if (linked_id != u64_max) {
                    found_case(linked_id, cur_p);
                } else {
                    id_stack.push(cur_p.childs_id[0]);
                    id_stack.push(cur_p.childs_id[1]);
                    id_stack.push(cur_p.childs_id[2]);
                    id_stack.push(cur_p.childs_id[3]);
                    id_stack.push(cur_p.childs_id[4]);
                    id_stack.push(cur_p.childs_id[5]);
                    id_stack.push(cur_p.childs_id[6]);
                    id_stack.push(cur_p.childs_id[7]);
                }
            }
        }
    }

    inline void host_for_each_leafs(
        std::function<bool(u64, PtNode pnode)> interact_cd,
        std::function<void(u64, PtNode)> found_case) {
        StackEntry stack_loc{false};

        sycl::host_accessor tree{shambase::get_check_ref(serial_tree_buf), sycl::read_only};
        sycl::host_accessor lpid{shambase::get_check_ref(linked_patch_ids_buf), sycl::read_only};

        host_for_each_leafs_internal(interact_cd, found_case, tree, lpid);
    }

    /**
     * @brief accesor to the number of level in the tree
     *
     * @return const u32& number of level
     */
    inline const u32 &get_level_count() { return level_count; }

    /**
     * @brief accesor to the number of element in the tree
     *
     * @return const u32& number of element
     */
    inline u32 get_element_count() { return serial_tree.size(); }

    /**
     * @brief accessor to the ids of the roots in the serial tree, in the order of
     * PatchTree::roots_id
     */
    inline const std::vector<u64> &get_roots_ids() const { return roots_ids; }

    inline static SerialPatchTree<fp_prec_vec> build(PatchScheduler &sched) {
        return SerialPatchTree<fp_prec_vec>(
            sched.patch_tree, sched.get_patch_transform<fp_prec_vec>());
    }

    template<class T, class Func>
    inline shamrock::patch::PatchtreeFieldLegacy<T> make_patch_tree_field_legacy(
        PatchScheduler &sched,
        sycl::queue &queue,
        const shamrock::patch::PatchField<T> &pfield,
        Func &&reducer) {
        __shamrock_stack_entry();

        shamrock::patch::PatchtreeFieldLegacy<T> ptfield;
        ptfield.allocate(get_element_count());

        {
            __shamrock_stack_entry();
            sycl::host_accessor lpid{
                shambase::get_check_ref(linked_patch_ids_buf), sycl::read_only};
            sycl::host_accessor tree_field{
                shambase::get_check_ref(ptfield.internal_buf), sycl::write_only, sycl::no_init};

            // init reduction
            std::unordered_map<u64, u64> &idp_to_gid = sched.patch_list.id_patch_to_global_idx;

#pragma omp parallel for
            for (u64 idx = 0; idx < get_element_count(); idx++) {
                tree_field[idx] = (lpid[idx] != u64_max) ? pfield.get(lpid[idx]) : T();
            }
        }

        sycl::range<1> range{get_element_count()};
        u32 end_loop = get_level_count();

        for (u32 level = 0; level < end_loop; level++) {
            queue.submit([&](sycl::handler &cgh) {
                sycl::accessor tree{shambase::get_check_ref(serial_tree_buf), cgh, sycl::read_only};
                sycl::accessor f{
                    shambase::get_check_ref(ptfield.internal_buf), cgh, sycl::read_write};

                cgh.parallel_for(range, [=](sycl::item<1> item) {
                    u64 i = (u64) item.get_id(0);

                    std::array<u64, 8> n = tree[i].childs_id;

                    if (n[0] != u64_max) {
                        f[i] = reducer(
                            f[n[0]], f[n[1]], f[n[2]], f[n[3]], f[n[4]], f[n[5]], f[n[6]], f[n[7]]);
                    }
                });
            });
        }
        return ptfield;
    }

    /**
     * @brief Make a field on the tree nodes from a field on the patches
     *
     * The leaves get the value of their patch, and every other node the reduction of the values
     * of its 8 childs. The tree buffers must be attached (see attach_buf).
     *
     * @param dev_sched device scheduler on which the field is allocated and computed
     * @param pfield value of every (global) patch
     * @param reducer functor returning the value of a node from the ones of its 8 childs (in order)
     * @return the field, indexed like the serial tree
     */
    template<class T, class Func>
    inline shamrock::patch::PatchtreeField<T> make_patch_tree_field(
        const sham::DeviceScheduler_ptr &dev_sched,
        const shamrock::patch::PatchField<T> &pfield,
        Func &&reducer) {
        __shamrock_stack_entry();

        const u32 node_count = get_element_count();

        // init reduction
        std::vector<T> init_values(node_count);
        {
            __shamrock_stack_entry();
            sycl::host_accessor lpid{
                shambase::get_check_ref(linked_patch_ids_buf), sycl::read_only};

#pragma omp parallel for
            for (u64 idx = 0; idx < node_count; idx++) {
                init_values[idx] = (lpid[idx] != u64_max) ? pfield.get(lpid[idx]) : T();
            }
        }

        shamrock::patch::PatchtreeField<T> ptfield(dev_sched);
        ptfield.allocate(node_count);
        ptfield.internal_buf.copy_from_stdvec(init_values);

        // each pass makes one more level final, starting from the deepest one, so that after
        // get_level_count() passes the roots are final
        const u32 end_loop = get_level_count();
        for (u32 level = 0; level < end_loop; level++) {
            sham::kernel_call_hndl(
                dev_sched->get_queue(),
                sham::MultiRef{},
                sham::MultiRef{ptfield.internal_buf},
                node_count,
                [&](u32 n, T *f) {
                    return [&, n, f](sycl::handler &cgh) {
                        sycl::accessor tree{
                            shambase::get_check_ref(serial_tree_buf), cgh, sycl::read_only};

                        cgh.parallel_for(sycl::range<1>{n}, [=](sycl::item<1> item) {
                            u64 i = (u64) item.get_id(0);

                            std::array<u64, 8> c = tree[i].childs_id;

                            if (c[0] != u64_max) {
                                f[i] = reducer(
                                    f[c[0]],
                                    f[c[1]],
                                    f[c[2]],
                                    f[c[3]],
                                    f[c[4]],
                                    f[c[5]],
                                    f[c[6]],
                                    f[c[7]]);
                            }
                        });
                    };
                });
        }

        return ptfield;
    }

    inline void dump_dat() {
        for (u64 idx = 0; idx < get_element_count(); idx++) {
            std::cout << idx << " (" << serial_tree[idx].childs_id[0] << ", "
                      << serial_tree[idx].childs_id[1] << ", " << serial_tree[idx].childs_id[2]
                      << ", " << serial_tree[idx].childs_id[3] << ", "
                      << serial_tree[idx].childs_id[4] << ", " << serial_tree[idx].childs_id[5]
                      << ", " << serial_tree[idx].childs_id[6] << ", "
                      << serial_tree[idx].childs_id[7] << ")";

            std::cout << " (" << serial_tree[idx].box_min.x() << ", "
                      << serial_tree[idx].box_min.y() << ", " << serial_tree[idx].box_min.z()
                      << ")";

            std::cout << " (" << serial_tree[idx].box_max.x() << ", "
                      << serial_tree[idx].box_max.y() << ", " << serial_tree[idx].box_max.z()
                      << ")";

            std::cout << " = " << linked_patch_ids[idx];

            std::cout << std::endl;
        }
    }

    sycl::buffer<u64> compute_patch_owner(
        sham::DeviceScheduler_ptr dev_sched,
        sham::DeviceBuffer<fp_prec_vec> &position_buffer,
        u32 len,
        u64 current_patch_id          = u64_max,
        fp_prec_vec current_patch_min = {},
        fp_prec_vec current_patch_max = {});
};

template<class vec>
sycl::buffer<u64> SerialPatchTree<vec>::compute_patch_owner(
    sham::DeviceScheduler_ptr dev_sched,
    sham::DeviceBuffer<vec> &position_buffer,
    u32 len,
    u64 current_patch_id,
    vec current_patch_min,
    vec current_patch_max) {
    sycl::buffer<u64> new_owned_id(len);

    using namespace shamrock::patch;

    sham::DeviceBuffer<u64> roots(roots_ids.size(), dev_sched);
    roots.copy_from_stdvec(roots_ids);

    auto &q = dev_sched->get_queue();

    sham::EventList depends_list;
    auto pos      = position_buffer.get_read_access(depends_list);
    auto roots_id = roots.get_read_access(depends_list);

    auto e = q.submit(depends_list, [&](sycl::handler &cgh) {
        sycl::accessor tnode{shambase::get_check_ref(serial_tree_buf), cgh, sycl::read_only};
        sycl::accessor linked_node_id{
            shambase::get_check_ref(linked_patch_ids_buf), cgh, sycl::read_only};
        sycl::accessor new_id{new_owned_id, cgh, sycl::write_only, sycl::no_init};

        u32 root_cnt = roots_ids.size();
        auto max_lev = get_level_count();

        u64 cur_pid     = current_patch_id;
        vec cur_box_min = current_patch_min;
        vec cur_box_max = current_patch_max;

        using PtNode = shamrock::scheduler::SerialPatchNode<vec>;

        cgh.parallel_for(sycl::range(len), [=](sycl::item<1> item) {
            u32 i = (u32) item.get_id(0);

            auto xyz = pos[i];

            // the object is still in its current patch, skip the tree traversal
            if (cur_pid != u64_max && Patch::is_in_patch_converted(xyz, cur_box_min, cur_box_max)) {
                new_id[i] = cur_pid;
                return;
            }

            u64 current_node = 0;

            // find the correct root to start the search
            for (u32 iroot = 0; iroot < root_cnt; iroot++) {
                u32 root_id      = roots_id[iroot];
                PtNode root_node = tnode[root_id];

                if (Patch::is_in_patch_converted(xyz, root_node.box_min, root_node.box_max)) {
                    current_node = root_id;
                    break;
                }
            }

            u64 result_node = u64_max;

            for (u32 step = 0; step < max_lev + 1; step++) {
                PtNode cur_node = tnode[current_node];

                if (cur_node.childs_id[0] != u64_max) {

                    if (Patch::is_in_patch_converted(
                            xyz,
                            tnode[cur_node.childs_id[0]].box_min,
                            tnode[cur_node.childs_id[0]].box_max)) {
                        current_node = cur_node.childs_id[0];
                    } else if (
                        Patch::is_in_patch_converted(
                            xyz,
                            tnode[cur_node.childs_id[1]].box_min,
                            tnode[cur_node.childs_id[1]].box_max)) {
                        current_node = cur_node.childs_id[1];
                    } else if (
                        Patch::is_in_patch_converted(
                            xyz,
                            tnode[cur_node.childs_id[2]].box_min,
                            tnode[cur_node.childs_id[2]].box_max)) {
                        current_node = cur_node.childs_id[2];
                    } else if (
                        Patch::is_in_patch_converted(
                            xyz,
                            tnode[cur_node.childs_id[3]].box_min,
                            tnode[cur_node.childs_id[3]].box_max)) {
                        current_node = cur_node.childs_id[3];
                    } else if (
                        Patch::is_in_patch_converted(
                            xyz,
                            tnode[cur_node.childs_id[4]].box_min,
                            tnode[cur_node.childs_id[4]].box_max)) {
                        current_node = cur_node.childs_id[4];
                    } else if (
                        Patch::is_in_patch_converted(
                            xyz,
                            tnode[cur_node.childs_id[5]].box_min,
                            tnode[cur_node.childs_id[5]].box_max)) {
                        current_node = cur_node.childs_id[5];
                    } else if (
                        Patch::is_in_patch_converted(
                            xyz,
                            tnode[cur_node.childs_id[6]].box_min,
                            tnode[cur_node.childs_id[6]].box_max)) {
                        current_node = cur_node.childs_id[6];
                    } else if (
                        Patch::is_in_patch_converted(
                            xyz,
                            tnode[cur_node.childs_id[7]].box_min,
                            tnode[cur_node.childs_id[7]].box_max)) {
                        current_node = cur_node.childs_id[7];
                    }

                } else {

                    result_node = linked_node_id[current_node];
                    break;
                }
            }

            new_id[i] = result_node;
        });
    });

    position_buffer.complete_event_state(e);
    roots.complete_event_state(e);

    return new_owned_id;
}
