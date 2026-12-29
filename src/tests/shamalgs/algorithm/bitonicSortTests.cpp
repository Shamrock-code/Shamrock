// -------------------------------------------------------//
//
// SHAMROCK code for hydrodynamics
// Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
// SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
// Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
//
// -------------------------------------------------------//

#include "shamalgs/details/algorithm/bitonicSort_updated_usm.hpp"
#include "sortTests.hpp"

NEW_TEST(Unittest, "shamalgs/algorithm/details/bitonicSort_updated_usm", 1) {

    TestSortByKeyUSM<u32, u32> test(
        (TestSortByKeyUSM<u32, u32>::vFunctionCall)
            shamalgs::algorithm::details::sort_by_key_bitonic_updated_usm<u32, u32, 16>);
    test.check();
}
