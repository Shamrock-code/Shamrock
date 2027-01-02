// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shamsolvergraph/JsonSerializable.hpp"
#include "shamsolvergraph/edge/IDataEdgeSerializable.hpp"
#include "shamtest/shamtest.hpp"
#include <cmath>
#include <limits>
#include <memory>
#include <string>

NEW_TEST(Unittest, "shamsolvergraph/edge/IDataEdgeSerializable", 1) {
    using Edge = shamrock::solvergraph::IDataEdgeSerializable<f64>;

    Edge original("my_label", "my_tex");
    original.data = 3.14159;

    nlohmann::json j;
    original.to_json(j);

    { // validate the json format
        nlohmann::json j_expected
            = {{"data", original.data},
               {"label", "my_label"},
               {"tex_symbol", "my_tex"},
               {"type", "IDataEdgeSerializable<f64>"}};
        REQUIRE_EQUAL(j.dump(), j_expected.dump());
    }

    {
        Edge restored = Edge::from_json(j);

        REQUIRE_EQUAL(restored.data, original.data);
        REQUIRE_EQUAL(restored.get_label(), "my_label");
        REQUIRE_EQUAL(restored.get_raw_tex_symbol(), "my_tex");
        REQUIRE_EQUAL(restored.type_name(), "IDataEdgeSerializable<f64>");
    }

    {
        auto ptr      = shamrock::solvergraph::JsonSerializable::from_json(j);
        auto *as_edge = dynamic_cast<Edge *>(ptr.get());

        REQUIRE(as_edge != nullptr);
        REQUIRE_EQUAL(as_edge->data, original.data);
        REQUIRE_EQUAL(as_edge->get_label(), "my_label");
        REQUIRE_EQUAL(as_edge->get_raw_tex_symbol(), "my_tex");
        REQUIRE_EQUAL(as_edge->type_name(), "IDataEdgeSerializable<f64>");
    }
}

NEW_TEST(Unittest, "shamsolvergraph/edge/IDataEdgeSerializable_nonfinite", 1) {
    using Edge = shamrock::solvergraph::IDataEdgeSerializable<f64>;

    auto roundtrip = [](f64 value, const std::string &expected_json) {
        Edge original("my_label", "my_tex");
        original.data = value;

        nlohmann::json j;
        original.to_json(j);
        REQUIRE_EQUAL(j.at("data").dump(), expected_json);

        return Edge::from_json(j).data;
    };

    const f64 inf = std::numeric_limits<f64>::infinity();

    REQUIRE_EQUAL(roundtrip(inf, "\"inf\""), inf);
    REQUIRE_EQUAL(roundtrip(-inf, "\"-inf\""), -inf);
    REQUIRE(std::isnan(roundtrip(std::numeric_limits<f64>::quiet_NaN(), "\"nan\"")));

    { // older dumps wrote non-finite values as null, read back as +inf
        nlohmann::json j
            = {{"data", nullptr},
               {"label", "my_label"},
               {"tex_symbol", "my_tex"},
               {"type", "IDataEdgeSerializable<f64>"}};
        REQUIRE_EQUAL(Edge::from_json(j).data, inf);
    }
}
