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

    /**
     * @brief Citation key -> its uses, ordered by key then by (node label, note)
     *
     * A distinct type (not an alias of the map) so that it can have its own Python binding.
     */
    struct CitationUses : public std::map<std::string, std::set<CitationUse>> {
        using std::map<std::string, std::set<CitationUse>>::map;

        /**
         * @brief One line per key with its uses, e.g.
         * @code
         * * Phantom_2018 (NodeA: forces, NodeB: forces)
         * * Zeus2d_main (NodeA: transport step)
         * @endcode
         */
        inline std::string to_string() const {
            std::string ret;
            for (const auto &[key, key_uses] : *this) {
                if (!ret.empty()) {
                    ret += "\n";
                }
                ret += "* " + key + " (";
                bool first = true;
                for (const auto &[label, note] : key_uses) {
                    if (!first) {
                        ret += ", ";
                    }
                    ret += label + ": " + note;
                    first = false;
                }
                ret += ")";
            }
            return ret;
        }
    };

    /// Key of the Shamrock code paper, always cited by the models' `get_bibliography()`
    inline constexpr const char *shamrock_paper_key = "DavidCleris.et.al2025";

} // namespace shamrock::solvergraph
