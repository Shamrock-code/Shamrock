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
 * @file DualNumber.hpp
 * @author Yona Lapeyre (yona.lapeyre@ens-lyon.fr)
 * @brief Dual numbers for forward mode automatic differentiation, usable in device code.
 *
 * A `DualNumber<T, n>` carries a value and its gradient with respect to `n` independent
 * variables. Writing a function once as a template on its scalar type and evaluating it on
 * dual numbers gives the value and the exact partial derivatives in a single pass (no step
 * size, no truncation error), at the cost of `n + 1` floating point operations per operation.
 *
 * \code{.cpp}
 * using D = shammath::DualNumber<f64, 2>;
 * D x = D::variable(1.5, 0);
 * D y = D::variable(0.3, 1);
 * D f = x * x * y + shammath::ad::sqrt(x);
 * // f.val == f(1.5, 0.3), f.grad[0] == df/dx, f.grad[1] == df/dy
 * \endcode
 *
 * Generic code that must run on both plain scalars and dual numbers calls the functions of
 * the `shammath::ad` namespace (`ad::sqrt`, `ad::value`), which dispatch on the argument type.
 */

#include "shambackends/sycl.hpp"
#include <type_traits>
#include <array>

namespace shammath {

    /**
     * @brief Dual number: a value and its gradient with respect to `n` variables
     *
     * @tparam T scalar type
     * @tparam n number of independent variables
     */
    template<class T, int n>
    struct DualNumber {

        static_assert(n > 0, "a dual number needs at least one derivative direction");

        /// Scalar type of the value and of the derivatives
        using Tscal = T;

        /// Number of independent variables
        static constexpr int nvar = n;

        /// Value
        T val;

        /// Partial derivatives of the value with respect to the `n` variables
        std::array<T, n> grad;

        /// Zero, with zero derivatives
        constexpr DualNumber() : val(0), grad{} {}

        /// A constant (zero derivatives)
        constexpr DualNumber(T v) : val(v), grad{} {}

        /// The independent variable number `i`, with value `v` (derivative 1 along `i`). `i` must
        /// be in [0, n) (not bounds-checked, as it is called in device kernels)
        static constexpr DualNumber variable(T v, int i) {
            DualNumber ret(v);
            ret.grad[i] = T(1);
            return ret;
        }

        /// Unary minus
        constexpr DualNumber operator-() const {
            DualNumber ret;
            ret.val = -val;
            for (int i = 0; i < n; i++) {
                ret.grad[i] = -grad[i];
            }
            return ret;
        }

        /// Unary plus
        constexpr DualNumber operator+() const { return *this; }

        /// In place addition
        constexpr DualNumber &operator+=(const DualNumber &b) {
            val += b.val;
            for (int i = 0; i < n; i++) {
                grad[i] += b.grad[i];
            }
            return *this;
        }

        /// In place subtraction
        constexpr DualNumber &operator-=(const DualNumber &b) {
            val -= b.val;
            for (int i = 0; i < n; i++) {
                grad[i] -= b.grad[i];
            }
            return *this;
        }

        /// In place product, (ab)' = a'b + ab'
        constexpr DualNumber &operator*=(const DualNumber &b) {
            for (int i = 0; i < n; i++) {
                grad[i] = grad[i] * b.val + val * b.grad[i];
            }
            val *= b.val;
            return *this;
        }

        /// In place division, (a/b)' = (a' - (a/b) b') / b
        constexpr DualNumber &operator/=(const DualNumber &b) {
            T inv_b = T(1) / b.val;
            val *= inv_b;
            for (int i = 0; i < n; i++) {
                grad[i] = (grad[i] - val * b.grad[i]) * inv_b;
            }
            return *this;
        }
    };

    namespace details {
        /// True for the plain arithmetic types that can be mixed with a dual number
        template<class S>
        inline constexpr bool is_dual_scalar_v = std::is_arithmetic_v<S>;
    } // namespace details

    // dual (op) dual

    /// Sum of two dual numbers
    template<class T, int n>
    inline constexpr DualNumber<T, n> operator+(DualNumber<T, n> a, const DualNumber<T, n> &b) {
        return a += b;
    }

    /// Difference of two dual numbers
    template<class T, int n>
    inline constexpr DualNumber<T, n> operator-(DualNumber<T, n> a, const DualNumber<T, n> &b) {
        return a -= b;
    }

    /// Product of two dual numbers
    template<class T, int n>
    inline constexpr DualNumber<T, n> operator*(DualNumber<T, n> a, const DualNumber<T, n> &b) {
        return a *= b;
    }

    /// Quotient of two dual numbers
    template<class T, int n>
    inline constexpr DualNumber<T, n> operator/(DualNumber<T, n> a, const DualNumber<T, n> &b) {
        return a /= b;
    }

    // dual (op) scalar and scalar (op) dual. The scalar is a template parameter, so that
    // integer literals and mixed precision constants work without explicit casts.

    /// dual + scalar
    template<class T, int n, class S, std::enable_if_t<details::is_dual_scalar_v<S>, int> = 0>
    inline constexpr DualNumber<T, n> operator+(DualNumber<T, n> a, S b) {
        a.val += T(b);
        return a;
    }

    /// scalar + dual
    template<class T, int n, class S, std::enable_if_t<details::is_dual_scalar_v<S>, int> = 0>
    inline constexpr DualNumber<T, n> operator+(S a, DualNumber<T, n> b) {
        b.val += T(a);
        return b;
    }

    /// dual - scalar
    template<class T, int n, class S, std::enable_if_t<details::is_dual_scalar_v<S>, int> = 0>
    inline constexpr DualNumber<T, n> operator-(DualNumber<T, n> a, S b) {
        a.val -= T(b);
        return a;
    }

    /// scalar - dual
    template<class T, int n, class S, std::enable_if_t<details::is_dual_scalar_v<S>, int> = 0>
    inline constexpr DualNumber<T, n> operator-(S a, const DualNumber<T, n> &b) {
        DualNumber<T, n> ret = -b;
        ret.val += T(a);
        return ret;
    }

    /// dual * scalar
    template<class T, int n, class S, std::enable_if_t<details::is_dual_scalar_v<S>, int> = 0>
    inline constexpr DualNumber<T, n> operator*(DualNumber<T, n> a, S b) {
        T s = T(b);
        a.val *= s;
        for (int i = 0; i < n; i++) {
            a.grad[i] *= s;
        }
        return a;
    }

    /// scalar * dual
    template<class T, int n, class S, std::enable_if_t<details::is_dual_scalar_v<S>, int> = 0>
    inline constexpr DualNumber<T, n> operator*(S a, const DualNumber<T, n> &b) {
        return b * a;
    }

    /// dual / scalar
    template<class T, int n, class S, std::enable_if_t<details::is_dual_scalar_v<S>, int> = 0>
    inline constexpr DualNumber<T, n> operator/(DualNumber<T, n> a, S b) {
        T inv = T(1) / T(b);
        a.val *= inv;
        for (int i = 0; i < n; i++) {
            a.grad[i] *= inv;
        }
        return a;
    }

    /// scalar / dual, (s/b)' = -(s/b) b' / b
    template<class T, int n, class S, std::enable_if_t<details::is_dual_scalar_v<S>, int> = 0>
    inline constexpr DualNumber<T, n> operator/(S a, const DualNumber<T, n> &b) {
        DualNumber<T, n> ret;
        T inv_b = T(1) / b.val;
        ret.val = T(a) * inv_b;
        for (int i = 0; i < n; i++) {
            ret.grad[i] = -ret.val * b.grad[i] * inv_b;
        }
        return ret;
    }

    /**
     * @brief Functions that accept both plain scalars and dual numbers
     *
     * Generic code templated on its scalar type calls these instead of `sycl::sqrt` & co, so
     * that the same source evaluates either the value alone or the value and its gradient.
     */
    namespace ad {

        /// Value of a plain scalar (itself)
        template<class T>
        inline constexpr T value(T a) {
            return a;
        }

        /// Value of a dual number (drops the derivatives)
        template<class T, int n>
        inline constexpr T value(const DualNumber<T, n> &a) {
            return a.val;
        }

        /// Square root of a plain scalar
        template<class T>
        inline T sqrt(T a) {
            return sycl::sqrt(a);
        }

        /// Square root of a dual number, (sqrt a)' = a' / (2 sqrt a)
        template<class T, int n>
        inline DualNumber<T, n> sqrt(const DualNumber<T, n> &a) {
            DualNumber<T, n> ret;
            ret.val   = sycl::sqrt(a.val);
            T half_dv = T(0.5) / ret.val;
            for (int i = 0; i < n; i++) {
                ret.grad[i] = a.grad[i] * half_dv;
            }
            return ret;
        }

    } // namespace ad

} // namespace shammath
