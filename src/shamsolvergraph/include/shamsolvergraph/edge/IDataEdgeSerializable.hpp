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
 * @file IDataEdgeSerializable.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief
 *
 */

#include "shambase/exception.hpp"
#include "shambase/numeric_limits.hpp"
#include "shambase/pre_main_call.hpp"
#include "shambase/type_name_info.hpp"
#include "nlohmann/json_fwd.hpp"
#include "shamsolvergraph/JsonSerializable.hpp"
#include "shamsolvergraph/edge/IDataEdge.hpp"
#include <type_traits>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace shamrock::solvergraph {

    template<class T>
    class IDataEdgeSerializable : public IDataEdge<T>, public JsonSerializable {
        public:
        using IDataEdge<T>::IDataEdge;
        using IDataEdge<T>::data;

        void _impl_to_json(nlohmann::json &j) const override {
            j["data"] = data;
            if constexpr (std::is_floating_point_v<T>) {
                // JSON has no inf/nan (nlohmann would write null), store them as strings
                if (!std::isfinite(data)) {
                    j["data"] = std::isnan(data) ? "nan" : (data > 0 ? "inf" : "-inf");
                }
            }
            j["label"]      = this->get_label();
            j["tex_symbol"] = this->get_raw_tex_symbol();
        };

        static IDataEdgeSerializable<T> from_json(const nlohmann::json &j) {
            std::string label      = j.at("label").get<std::string>();
            std::string tex_symbol = j.at("tex_symbol").get<std::string>();

            auto tmp      = IDataEdgeSerializable<T>(label, tex_symbol);
            const auto &d = j.at("data");
            if constexpr (std::is_floating_point_v<T>) {
                // older dumps wrote non-finite values as null (e.g. an infinite cfl)
                if (d.is_null()) {
                    tmp.data = shambase::get_infty<T>();
                    return tmp;
                }
                if (d.is_string()) {
                    const std::string s = d.get<std::string>();
                    if (s == "inf") {
                        tmp.data = shambase::get_infty<T>();
                    } else if (s == "-inf") {
                        tmp.data = -shambase::get_infty<T>();
                    } else if (s == "nan") {
                        tmp.data = std::numeric_limits<T>::quiet_NaN();
                    } else {
                        shambase::throw_with_loc<std::invalid_argument>(
                            "unknown non-finite value in edge " + label + ": " + s);
                    }
                    return tmp;
                }
            }
            tmp.data = d.get<T>();
            return tmp;
        };

        inline static std::string type_name_static() {
            return "IDataEdgeSerializable<" + shambase::get_type_name<T>() + ">";
        }

        std::string type_name() const override { return type_name_static(); };
    };

} // namespace shamrock::solvergraph

#define REGISTER_IDATAEDGESERIALIZABLE(Tin)                                                        \
    PRE_MAIN_FUNCTION_CALL([&]() {                                                                 \
        using T        = Tin;                                                                      \
        auto &instance = shamrock::solvergraph::JsonSerializable_registry::instance();             \
        if (!instance.is_type_registered(T::type_name_static())) {                                 \
            instance.register_type<T>(T::type_name_static());                                      \
        }                                                                                          \
    })

REGISTER_IDATAEDGESERIALIZABLE(shamrock::solvergraph::IDataEdgeSerializable<f64>);
