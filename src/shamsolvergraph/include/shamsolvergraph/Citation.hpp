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
 * @file Citation.hpp
 * @author Timothée David--Cléris (tim.shamrock@proton.me)
 * @brief A reference to a paper cited by a solver graph node
 */

#include <map>
#include <set>
#include <string>
#include <utility>

namespace shamrock::solvergraph {

    /**
     * @brief A paper cited by a node, by its BibTeX key, with a short note on what it is used for
     *
     * @code{.cpp}
     * std::vector<Citation> _impl_get_citations() const override {
     *     return {{"Paczynski1980", "pseudo-Newtonian potential"}};
     * }
     * @endcode
     */
    struct Citation {
        /// BibTeX key of the cited paper
        std::string key;
        /// What the paper is used for in this node, e.g. "pseudo-Newtonian potential"
        std::string note;
    };

    /// One use of a paper: the label of the citing node, and the note it gave
    using CitationUse = std::pair<std::string, std::string>;

    /// Citation key -> its uses, ordered by key then by (node label, note)
    using CitationUses = std::map<std::string, std::set<CitationUse>>;

} // namespace shamrock::solvergraph
