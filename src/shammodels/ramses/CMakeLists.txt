# ~~~
# SHAMROCK code for hydrodynamics
# Copyright (c) 2021-2026 Timothée David--Cléris <tim.shamrock@proton.me>
# SPDX-License-Identifier: CeCILL Free Software License Agreement v2.1
# Shamrock is licensed under the CeCILL 2.1 License, see LICENSE for more information
# ~~~

cmake_minimum_required(VERSION 3.9...3.10)

project(Shammodels_ramses CXX C)

set(Sources
    src/Model.cpp
    src/pyRamsesModel.cpp
    src/Solver.cpp
    src/modules/NodeComputeFlux.cpp
    src/modules/ApplyDragIRK1.cpp
    src/modules/ApplyDragExpo.cpp
    src/modules/ForwardEulerGas.cpp
    src/modules/ForwardEulerDust.cpp
    src/modules/AddExtForceConstantGravity.cpp
    src/modules/AddExtForcePointMassGravity.cpp
    src/modules/AddExtForceVerticalDiscPotential.cpp
    src/modules/AddExtForceField.cpp
    src/modules/ComputeNextRho.cpp
    src/modules/ApplyExtForceGas.cpp
    src/modules/ApplyExtForceDust.cpp
    src/modules/ApplyExtForceGasTrapezoidal.cpp
    src/modules/ApplyExtForceDustTrapezoidal.cpp
    src/modules/BarotropicEnergyReset.cpp
    src/modules/AMRGridRefinementHandler.cpp
    src/modules/AMRCriterion_JeansLength.cpp
    src/modules/AMRCriterion_Mass.cpp
    src/modules/AMRCriterion_PseudoGradient.cpp
    src/modules/AMRCriterion_Shear.cpp
    src/modules/AnalysisSodTube.cpp
    src/modules/AMRSetup.cpp
    src/modules/ReorderAMRBlocks.cpp
    src/modules/ComputeCFL.cpp
    src/modules/ConsToPrimGasAdiabatic.cpp
    src/modules/ConsToPrimGasBarotropic.cpp
    src/modules/ConsToPrimDust.cpp
    src/modules/EulerTimeDerivativeGasAdiabatic.cpp
    src/modules/EulerTimeDerivativeGasBarotropic.cpp
    src/modules/EulerTimeDerivativeDust.cpp
    src/modules/ComputeCellAABB.cpp
    src/modules/NodeBuildCLBVH.cpp
    src/modules/NodeBuildTrees.cpp
    src/modules/FindBlockNeigh.cpp
    src/modules/BlockNeighToCellNeigh.cpp
    src/modules/SlopeLimitedGradient.cpp
    src/modules/ComputeMass.cpp
    src/modules/ComputeSumOverV.cpp
    src/modules/InterpolateToFace.cpp
    src/modules/CGInit.cpp
    src/modules/NodeSpMVPoisson3D.cpp
    src/modules/NodeCGLoop.cpp
    src/modules/NodeJacobiPreconditioner.cpp
    src/modules/BiCGSTABInit.cpp
    src/modules/NodeBiCGSTABLoop.cpp
    src/modules/NodeSelfGravityAcceleration.cpp
    src/modules/ComputeAMRLevel.cpp
    src/modules/ResidualDot.cpp
    src/modules/FindGhostLayerCandidates.cpp
    src/modules/FindGhostLayerIndices.cpp
    src/modules/ExtractGhostLayer.cpp
    src/modules/TransformGhostLayer.cpp
    src/modules/FuseGhostLayer.cpp
    src/modules/render/GridRender.cpp
    src/modules/ComputeCoordinates.cpp
    src/modules/SumFluxHydro.cpp
    src/modules/SumFluxDust.cpp
    src/SolverConfig.cpp
)

if(SHAMROCK_USE_SHARED_LIB)
    message("-- adding shammodels_ramses target (Shared lib)")
    add_library(shammodels_ramses SHARED ${Sources})
else()
    message("-- adding shammodels_ramses target (object lib)")
    add_library(shammodels_ramses OBJECT ${Sources})
endif()

add_library(shammodels_ramses::shammodels_ramses ALIAS shammodels_ramses)

target_link_libraries(shammodels_ramses PUBLIC shambackends)
target_link_libraries(shammodels_ramses PUBLIC shamlib)
target_link_libraries(shammodels_ramses PUBLIC shammath)
target_link_libraries(shammodels_ramses PUBLIC shamphys)
target_link_libraries(shammodels_ramses PUBLIC shamsys)
target_link_libraries(shammodels_ramses PUBLIC shammodels_common)
target_link_libraries(shammodels_ramses PUBLIC nlohmann_json::nlohmann_json)

target_include_directories(
    shammodels_ramses PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_LIST_DIR}/include>"
                             "$<INSTALL_INTERFACE:include>"
)
