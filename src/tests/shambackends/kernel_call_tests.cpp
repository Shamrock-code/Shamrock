// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shambase/DistributedData.hpp"
#include "shambase/SourceLocation.hpp"
#include "shambackends/DeviceBuffer.hpp"
#include "shambackends/DeviceScheduler.hpp"
#include "shambackends/kernel_call.hpp"
#include "shamsys/NodeInstance.hpp"
#include "shamtest/details/TestResult.hpp"
#include "shamtest/shamtest.hpp"
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

NEW_TEST(Unittest, "shambackends/kernel_call", 1) {

    using T = f64;

    auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

    sham::DeviceBuffer<T> rho_field = sham::DeviceBuffer<T>{4, dev_sched};

    sham::DeviceBuffer<T> uint_field = sham::DeviceBuffer<T>{4, dev_sched};

    sham::DeviceBuffer<T> P_field = sham::DeviceBuffer<T>{4, dev_sched};

    sham::DeviceBuffer<T> cs_field = sham::DeviceBuffer<T>{4, dev_sched};

    std::vector<T> rho_ref = {1, 2, 3, 4};
    rho_field.copy_from_stdvec(rho_ref);

    std::vector<T> uint_ref = {1, 2, 3, 4};
    uint_field.copy_from_stdvec(uint_ref);

    std::vector<T> P_ref = rho_ref;
    P_field.copy_from_stdvec(P_ref);

    std::vector<T> cs_ref = uint_ref;
    cs_field.copy_from_stdvec(cs_ref);

    u32 size = rho_field.get_size();

    const auto &rho_field_const  = rho_field;
    const auto &uint_field_const = uint_field;

    sham::kernel_call(
        dev_sched->get_queue(),
        sham::MultiRef{rho_field_const, uint_field_const},
        sham::MultiRef{P_field, cs_field},
        size,
        [](u32 i,
           const T *__restrict rho,
           const T *__restrict U,
           T *__restrict P,
           T *__restrict cs) {
            T r = rho[i];
            T u = U[i];

            P[i]  = r;
            cs[i] = u;
        });
    sham::kernel_call(
        dev_sched->get_queue(),
        sham::MultiRef{rho_field_const, uint_field_const},
        sham::MultiRef{P_field, cs_field},
        size,
        [](u32 i,
           const T *__restrict rho,
           const T *__restrict U,
           T *__restrict P,
           T *__restrict cs) {
            T r = rho[i];
            T u = U[i];

            P[i]  = r;
            cs[i] = u;
        });
    REQUIRE_EQUAL(P_field.copy_to_stdvec(), P_ref);
    REQUIRE_EQUAL(cs_field.copy_to_stdvec(), cs_ref);

    // MultiRefOpt with all buffers supplied
    P_field.fill(0);
    cs_field.fill(0);

    sham::kernel_call(
        dev_sched->get_queue(),
        sham::MultiRefOpt{rho_field, uint_field},
        sham::MultiRefOpt{P_field, cs_field},
        size,
        [](u32 i,
           const T *__restrict rho,
           const T *__restrict U,
           T *__restrict P,
           T *__restrict cs) {
            T r = rho[i];
            T u = U[i];

            P[i]  = r;
            cs[i] = u;
        });
    REQUIRE_EQUAL(P_field.copy_to_stdvec(), P_ref);
    REQUIRE_EQUAL(cs_field.copy_to_stdvec(), cs_ref);

    // MultiRefOpt with a nullopt (empty) buffer argument
    P_field.fill(0);
    cs_field.fill(0);

    sham::kernel_call(
        dev_sched->get_queue(),
        sham::MultiRefOpt{rho_field, uint_field, sham::empty_buf_ref<T>()},
        sham::MultiRefOpt{P_field, cs_field},
        size,
        [](u32 i,
           const T *__restrict rho,
           const T *__restrict U,
           const T *__restrict should_be_nullptr /*unused*/,
           T *__restrict P,
           T *__restrict cs) {
            T r = rho[i];
            T u = U[i];

            P[i]  = (should_be_nullptr == nullptr) ? r : 0;
            cs[i] = (should_be_nullptr == nullptr) ? u : 0;
        });
    REQUIRE_EQUAL(P_field.copy_to_stdvec(), P_ref);
    REQUIRE_EQUAL(cs_field.copy_to_stdvec(), cs_ref);
}

NEW_TEST(Unittest, "shambackends/kernel_call_hndl", 1) {

    using T = f64;

    auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();

    sham::DeviceBuffer<T> rho_field = sham::DeviceBuffer<T>{4, dev_sched};

    sham::DeviceBuffer<T> uint_field = sham::DeviceBuffer<T>{4, dev_sched};

    sham::DeviceBuffer<T> P_field = sham::DeviceBuffer<T>{4, dev_sched};

    sham::DeviceBuffer<T> cs_field = sham::DeviceBuffer<T>{4, dev_sched};

    std::vector<T> rho_ref = {1, 2, 3, 4};
    rho_field.copy_from_stdvec(rho_ref);

    std::vector<T> uint_ref = {1, 2, 3, 4};
    uint_field.copy_from_stdvec(uint_ref);

    std::vector<T> P_ref = rho_ref;
    P_field.copy_from_stdvec(P_ref);

    std::vector<T> cs_ref = uint_ref;
    cs_field.copy_from_stdvec(cs_ref);

    u32 size = rho_field.get_size();

    const auto &rho_field_const  = rho_field;
    const auto &uint_field_const = uint_field;

    sham::kernel_call_hndl(
        dev_sched->get_queue(),
        sham::MultiRef{rho_field_const, uint_field_const},
        sham::MultiRef{P_field, cs_field},
        size,
        [](u32 n,
           const T *__restrict rho,
           const T *__restrict U,
           T *__restrict P,
           T *__restrict cs) {
            return [=](sycl::handler &cgh) {
                cgh.parallel_for(sycl::range<1>{n}, [=](sycl::item<1> item) {
                    T r = rho[item.get_linear_id()];
                    T u = U[item.get_linear_id()];

                    P[item.get_linear_id()]  = r;
                    cs[item.get_linear_id()] = u;
                });
            };
        });

    REQUIRE_EQUAL(P_field.copy_to_stdvec(), P_ref);
    REQUIRE_EQUAL(cs_field.copy_to_stdvec(), cs_ref);

    // MultiRefOpt with all buffers supplied
    P_field.fill(0);
    cs_field.fill(0);

    sham::kernel_call_hndl(
        dev_sched->get_queue(),
        sham::MultiRefOpt{rho_field, uint_field},
        sham::MultiRefOpt{P_field, cs_field},
        size,
        [](u32 n,
           const T *__restrict rho,
           const T *__restrict U,
           T *__restrict P,
           T *__restrict cs) {
            return [=](sycl::handler &cgh) {
                cgh.parallel_for(sycl::range<1>{n}, [=](sycl::item<1> item) {
                    T r = rho[item.get_linear_id()];
                    T u = U[item.get_linear_id()];

                    P[item.get_linear_id()]  = r;
                    cs[item.get_linear_id()] = u;
                });
            };
        });
    REQUIRE_EQUAL(P_field.copy_to_stdvec(), P_ref);
    REQUIRE_EQUAL(cs_field.copy_to_stdvec(), cs_ref);

    // MultiRefOpt with a nullopt (empty) buffer argument
    P_field.fill(0);
    cs_field.fill(0);

    sham::kernel_call_hndl(
        dev_sched->get_queue(),
        sham::MultiRefOpt{rho_field, uint_field, sham::empty_buf_ref<T>()},
        sham::MultiRefOpt{P_field, cs_field},
        size,
        [](u32 n,
           const T *__restrict rho,
           const T *__restrict U,
           const T *__restrict should_be_nullptr /*unused*/,
           T *__restrict P,
           T *__restrict cs) {
            return [=](sycl::handler &cgh) {
                cgh.parallel_for(sycl::range<1>{n}, [=](sycl::item<1> item) {
                    T r = rho[item.get_linear_id()];
                    T u = U[item.get_linear_id()];

                    P[item.get_linear_id()]  = (should_be_nullptr == nullptr) ? r : 0;
                    cs[item.get_linear_id()] = (should_be_nullptr == nullptr) ? u : 0;
                });
            };
        });
    REQUIRE_EQUAL(P_field.copy_to_stdvec(), P_ref);
    REQUIRE_EQUAL(cs_field.copy_to_stdvec(), cs_ref);
}

namespace {

    /// Accessor that always adds an event to the dependencies, so that the tests of the unconsumed
    /// EventList do not depend on whether a previous kernel is still running
    struct AccessorWithDependency {
        u32 complete_count = 0;

        int get_read_access(sham::EventList &depends_list) {
            depends_list.add_event(sycl::event{});
            return 42;
        }

        void complete_event_state(sycl::event) { complete_count++; }
    };

    using with_access_test_args = std::tuple<const f64 *, f64 *>;

    template<class Fct>
    using with_access_test_check
        = sham::details::with_access_callback_check<Fct, with_access_test_args>;

    using callback_ok        = sycl::event (*)(sham::EventList &, const f64 *, f64 *);
    using callback_void      = void (*)(sham::EventList &, const f64 *, f64 *);
    using callback_bad_ret   = int (*)(sham::EventList &, const f64 *, f64 *);
    using callback_bad_args  = sycl::event (*)(sham::EventList &, const f64 *);
    using callback_bad_const = sycl::event (*)(sham::EventList &, f64 *, f64 *);

    static_assert(with_access_test_check<callback_ok>::is_invocable);
    static_assert(with_access_test_check<callback_ok>::returns_event);
    static_assert(with_access_test_check<callback_void>::is_invocable);
    static_assert(!with_access_test_check<callback_void>::returns_event);
    static_assert(!with_access_test_check<callback_bad_ret>::returns_event);
    static_assert(!with_access_test_check<callback_bad_args>::is_invocable);
    static_assert(!with_access_test_check<callback_bad_const>::is_invocable);

} // namespace

NEW_TEST(Unittest, "shambackends/with_access", 1) {

    using T = f64;

    auto dev_sched = shamsys::instance::get_compute_scheduler_ptr();
    auto &q        = dev_sched->get_queue();

    const std::vector<T> ref   = {1, 2, 3, 4};
    const std::vector<T> zeros = {0, 0, 0, 0};

    sham::DeviceBuffer<T> src{4, dev_sched};
    sham::DeviceBuffer<T> dest{4, dev_sched};
    src.copy_from_stdvec(ref);
    dest.fill(0);

    const auto &src_const = src;

    auto copy = [&](sham::EventList &depends_list, const T *s, T *d) {
        return q.submit(depends_list, [&](sycl::handler &cgh) {
            cgh.memcpy(d, s, 4 * sizeof(T));
        });
    };

    // device work
    sham::with_access(sham::MultiRef{src_const}, sham::MultiRef{dest}, copy);
    REQUIRE_EQUAL(dest.copy_to_stdvec(), ref);

    // host work returning an empty event, between two kernels on the same buffer
    auto add_one = [&]() {
        sham::kernel_call(q, sham::MultiRef{}, sham::MultiRef{dest}, 4, [](u32 i, T *d) {
            d[i] += 1;
        });
    };

    add_one();
    sham::with_access(
        sham::MultiRef{}, sham::MultiRef{dest}, [&](sham::EventList &depends_list, T *d) {
            depends_list.wait();
            q.q.memcpy(d, ref.data(), 4 * sizeof(T)).wait();
            return sycl::event{};
        });
    add_one();
    REQUIRE_EQUAL(dest.copy_to_stdvec(), (std::vector<T>{2, 3, 4, 5}));

    // empty in_out, and both empty
    std::vector<T> host(4);
    sham::with_access(
        sham::MultiRef{src}, sham::MultiRef{}, [&](sham::EventList &depends_list, const T *s) {
            return q.submit(depends_list, [&](sycl::handler &cgh) {
                cgh.memcpy(host.data(), s, 4 * sizeof(T));
            });
        });
    src.synchronize();
    REQUIRE_EQUAL(host, ref);

    u32 call_count = 0;
    sham::with_access(sham::MultiRef{}, sham::MultiRef{}, [&](sham::EventList &) {
        call_count++;
        return sycl::event{};
    });
    REQUIRE_EQUAL(call_count, 1_u32);

    // optional buffers
    dest.fill(0);
    bool empty_is_null = false;
    sham::with_access(
        sham::MultiRefOpt{src, sham::empty_buf_ref<T>()},
        sham::MultiRefOpt{dest},
        [&](sham::EventList &depends_list, const T *s, const T *should_be_nullptr, T *d) {
            empty_is_null = should_be_nullptr == nullptr;
            return copy(depends_list, s, d);
        });
    REQUIRE(empty_is_null);
    REQUIRE_EQUAL(dest.copy_to_stdvec(), ref);

    // depends_list unused by the callback : throws, but the event states are completed
    AccessorWithDependency dep{};
    dest.fill(0);
    auto forget_depends_list = [&]() {
        sham::with_access(
            sham::MultiRef{dep}, sham::MultiRef{dest}, [](sham::EventList &, int, T *) {
                return sycl::event{};
            });
    };
    REQUIRE_EXCEPTION_THROW(forget_depends_list(), std::runtime_error);
    REQUIRE_EQUAL(dep.complete_count, 1_u32);
    REQUIRE_EQUAL(dest.copy_to_stdvec(), zeros);

    // callback throwing with unused dependencies : the original exception is forwarded and the
    // event states are left incomplete
    auto throwing_callback = [&]() {
        sham::with_access(
            sham::MultiRef{dep},
            sham::MultiRef{dest},
            [](sham::EventList &, int, T *) -> sycl::event {
                throw std::invalid_argument("from the callback");
            });
    };
    REQUIRE_EXCEPTION_THROW(throwing_callback(), std::invalid_argument);
    REQUIRE_EQUAL(dep.complete_count, 1_u32);
    REQUIRE_EXCEPTION_THROW((void) dest.copy_to_stdvec(), std::runtime_error);

    dest.complete_event_state(sycl::event{});
    REQUIRE_EQUAL(dest.copy_to_stdvec(), zeros);
}
