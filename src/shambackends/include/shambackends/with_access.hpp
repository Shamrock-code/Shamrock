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
 * @file with_access.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shambase/SourceLocation.hpp"
#include "shambase/stacktrace.hpp"
#include "shambackends/EventList.hpp"
#include "shambackends/kernel_call/MultiRef.hpp"
#include "shambackends/kernel_call/MultiRefOpt.hpp"
#include "shambackends/sycl.hpp"
#include <type_traits>
#include <tuple>
#include <utility>

namespace sham {

    namespace details {

        /// Check a with_access callback against the tuple of arguments it will be called with
        template<class Fct, class ArgsTuple>
        struct with_access_callback_check;

        template<class Fct, class... Ts>
        struct with_access_callback_check<Fct, std::tuple<Ts...>> {
            /// The signature that the callback should have
            using expected_signature = sycl::event(sham::EventList &, Ts...);

            /// Can the callback be called with the expected arguments (passed as lvalues)
            static constexpr bool is_invocable
                = std::is_invocable_v<Fct &, sham::EventList &, Ts &...>;

            /// Does the callback return exactly a sycl::event
            static constexpr bool returns_event = [] {
                if constexpr (is_invocable) {
                    return std::is_same_v<
                        std::invoke_result_t<Fct &, sham::EventList &, Ts &...>,
                        sycl::event>;
                } else {
                    return false;
                }
            }();
        };

        /// Always-false flag parameterized by the expected signature (shown in static_assert).
        template<class ExpectedFnSignature>
        inline constexpr bool matches_expected_with_access_signature = false;
    } // namespace details

    /**
     * @brief Call a function with access to the pointers of buffers, and register the event it
     * returns in those buffers.
     *
     * This is the counterpart of `kernel_call` for the work that it can not express (copies, MPI,
     * library calls, ...). The pointers are only handed to the callback, which must return the
     * event of the work that uses them. Hence one can not forget to complete the event state of a
     * buffer, nor destroy it between `get_write_access` and `complete_event_state`.
     *
     * The callback is called exactly once, on the host, as
     * @code{.cpp}
     * sycl::event fct(sham::EventList &depends_list, in pointers ..., in_out pointers ...);
     * @endcode
     * and a callback with another signature is a compile error.
     *
     * ## Device work
     * Submit using `depends_list` and return the resulting event :
     * @code{.cpp}
     * sham::with_access(
     *     sham::MultiRef{src},
     *     sham::MultiRef{dest},
     *     [&](sham::EventList &depends_list, const T *src_ptr, T *dest_ptr) {
     *         return q.submit(depends_list, [&](sycl::handler &cgh) {
     *             cgh.memcpy(dest_ptr, src_ptr, src.get_size() * sizeof(T));
     *         });
     *     });
     * @endcode
     *
     * ## Host work, blocking MPI calls
     * Wait for `depends_list`, do the work and return an empty event, as the work is then already
     * complete :
     * @code{.cpp}
     * sham::with_access(
     *     sham::MultiRef{},
     *     sham::MultiRef{buf},
     *     [&](sham::EventList &depends_list, T *ptr) {
     *         depends_list.wait();
     *         MPI_Recv(ptr, ...);
     *         return sycl::event{};
     *     });
     * @endcode
     *
     * ## Errors
     * - If the callback returns without using `depends_list` (neither submitting with it nor
     * waiting on it) while it holds events, the event states are completed, the dependencies are
     * waited for, and the destructor of the EventList throws a `std::runtime_error`.
     * - If the callback throws, the dependencies are waited for and the exception is forwarded. The
     *   buffers are left in an incomplete state (as for `kernel_call`), since whether some work was
     *   submitted is unknown.
     *
     * @warning The pointers must not be used outside of the callback, except by the work tracked by
     * the returned event.
     *
     * @param in The input MultiRef or MultiRefOpt (can be empty).
     * @param in_out The input/output MultiRef or MultiRefOpt (can be empty).
     * @param fct The callback, returning the `sycl::event` of the work using the pointers.
     */
    template<class RefIn, class RefOut, class Fct>
    void with_access(
        RefIn in, RefOut in_out, Fct &&fct, SourceLocation &&callsite = SourceLocation{}) {

        using args_types = decltype(std::tuple_cat(
            in.get_read_access(std::declval<sham::EventList &>()),
            in_out.get_write_access(std::declval<sham::EventList &>())));
        using check      = details::with_access_callback_check<Fct, args_types>;

        // checked before the call so that a bad callback does not cascade into further errors
        if constexpr (!check::is_invocable) {
            static_assert(
                details::matches_expected_with_access_signature<typename check::expected_signature>,
                "with_access callback is not invocable with the expected arguments; see "
                "matches_expected_with_access_signature<sycl::event(...)> for the required "
                "signature.");
        } else if constexpr (!check::returns_event) {
            static_assert(
                details::matches_expected_with_access_signature<typename check::expected_signature>,
                "with_access callback must return the sycl::event of the work using the pointers "
                "(or sycl::event{} if that work is already complete).");
        } else {
            __shamrock_stack_entry_with_callsite(callsite);

            sham::EventList depends_list{callsite};

            try {
                auto args = std::tuple_cat(
                    in.get_read_access(depends_list), in_out.get_write_access(depends_list));

                sycl::event e = std::apply(
                    [&](auto &...__acc) {
                        return fct(depends_list, __acc...);
                    },
                    args);

                in.complete_event_state(e);
                in_out.complete_event_state(e);
            } catch (...) {
                // The destructor of an EventList throws if it was not consumed, which would call
                // std::terminate during the unwinding and hide the original exception.
                depends_list.wait();
                throw;
            }
        }
    }

} // namespace sham
