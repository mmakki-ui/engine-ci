# engine/src/qwen4/CMakeLists.txt - CMake component `qwen4`: strata-qwen4, the Qwen4-35B-A3B one-engine adapter (step B3b).
# Form of engine/src/dsv41/CMakeLists.txt. Read only when engine/CMakeLists.txt has the hook and STRATA_BUILD_QWEN4=ON.
# Host headers: the loader, the sizes guard, the check of the file types (qwen4_lane_fmts.hpp), the PLE geometry and table choice (qwen4_ple.hpp), the trunk plan (qwen4_trunk.cuh), the family port (qwen4_family*.hpp). The CUDA files (*.cu) go in strata-qwen4 (below).
# The generated sizes header gen/qwen4_sizes.gen.h is made by tools/one/one_gen.py from gen/qwen4.layout.json and gen/qwen4.model-facts.txt
# (python3 -I -B tools/one/one_gen.py sizes --layout gen/qwen4.layout.json --model-facts gen/qwen4.model-facts.txt --out gen/qwen4_sizes.gen.h).
add_library(strata_qwen4_one INTERFACE)
target_include_directories(strata_qwen4_one INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/.." "${CMAKE_SOURCE_DIR}/include")
target_link_libraries(strata_qwen4_one INTERFACE strata_artifact)

if(STRATA_BUILD_TESTS)
  find_package(Threads REQUIRED)
  add_executable(qwen4_loader_guard_test "${CMAKE_SOURCE_DIR}/tests/one/qwen4_loader_guard_test.cpp")
  target_link_libraries(qwen4_loader_guard_test PRIVATE strata_qwen4_one Threads::Threads)
  add_test(NAME qwen4_loader_guard_test COMMAND qwen4_loader_guard_test "${CMAKE_CURRENT_SOURCE_DIR}/..")
  # U-B3b-2: the dual-quant lane parity test. It needs the CPU kernels (iq_avx2.cpp, in strata_kernels_cpu); the desk build is in the file head of the test (QWEN4_DQ_STANDALONE).
  if(TARGET strata_kernels_cpu)
    add_executable(qwen4_dual_quant_parity_test "${CMAKE_SOURCE_DIR}/tests/one/qwen4_dual_quant_parity_test.cpp")
    target_link_libraries(qwen4_dual_quant_parity_test PRIVATE strata_qwen4_one strata_kernels_cpu Threads::Threads)
    add_test(NAME qwen4_dual_quant_parity_test COMMAND qwen4_dual_quant_parity_test "${CMAKE_CURRENT_SOURCE_DIR}/..")
  endif()
  # U-B3b-3: the run-time PLE table test. PleTable, ngram_rows and PleReader are in strata_kernels (ngram.cpp, ple_reader.cpp); the test needs no CUDA device.
  # The CUDA postops (native_ple_postops.cu) have a desk test with a thread emulator: tests/one/b3b3cuda/run_emu.sh (not a CTest: it takes the frozen old file as an argument).
  if(TARGET strata_kernels)
    add_executable(qwen4_ple_table_test "${CMAKE_SOURCE_DIR}/tests/one/qwen4_ple_table_test.cpp")
    target_link_libraries(qwen4_ple_table_test PRIVATE strata_qwen4_one strata_kernels Threads::Threads)
    add_test(NAME qwen4_ple_table_test COMMAND qwen4_ple_table_test "${CMAKE_CURRENT_SOURCE_DIR}/..")
  endif()
  # U-B3b-4: the trunk host test (CPU references of the hyper-connection, M-RoPE and the sparse top_k indexer; B0-26 MEM accounting; the GDN chunk plan). It needs no CUDA device.
  # The CUDA kernels of qwen4_hc.cu and the GDN conv kernel have a desk test with a thread emulator: tests/one/b3b4cuda/run_emu.sh (not a CTest: it needs python3 and the shim).
  add_executable(qwen4_indexer_hc_test "${CMAKE_SOURCE_DIR}/tests/one/qwen4_indexer_hc_test.cpp")
  target_include_directories(qwen4_indexer_hc_test PRIVATE "${CMAKE_SOURCE_DIR}/tests/one/b3b4cuda")
  target_link_libraries(qwen4_indexer_hc_test PRIVATE strata_qwen4_one Threads::Threads)
  add_test(NAME qwen4_indexer_hc_test COMMAND qwen4_indexer_hc_test "${CMAKE_CURRENT_BINARY_DIR}")
  # U-B3b-4 fix turn 1: the hook bodies, the layer binding and lm_head (qwen4_layer_bind.hpp, qwen4_hooks.hpp), on a toy GGUF through the loader of U-B3b-1. It needs no CUDA device:
  # the kernels are behind TrunkOps and MoeRunner (recording objects in the test). The expert set has tests/one/e4/Q-EXP.sh.
  # The card side (qwen4_trunk_ops.cu) has no CTest: tests/one/b3b4cuda/run_syntax.sh checks its host calls with g++; nvcc and the card run are owed.
  add_executable(qwen4_trunk_hooks_test "${CMAKE_SOURCE_DIR}/tests/one/qwen4_trunk_hooks_test.cpp")
  target_link_libraries(qwen4_trunk_hooks_test PRIVATE strata_qwen4_one Threads::Threads)
  add_test(NAME qwen4_trunk_hooks_test COMMAND qwen4_trunk_hooks_test "${CMAKE_CURRENT_BINARY_DIR}")
  # U-B3b-5: the MTP block (qwen4_mtp.cuh), the KV format table (qwen4_kv_fmt.hpp) and strata_dr_resolve_nodes_live of core/one_drafter.hpp. It needs no CUDA device. The arguments: a scratch folder,
  # the alias file and the profile file of engine/data/one. The card side (qwen4_mtp.cu) has no CTest: tests/one/b3b4cuda/run_syntax.sh checks its host calls with g++; the three kernels of qwen4_hc.cu run
  # in run_emu.sh. nvcc and the card run are owed.
  add_executable(qwen4_mtp_drafter_test "${CMAKE_SOURCE_DIR}/tests/one/qwen4_mtp_drafter_test.cpp")
  target_link_libraries(qwen4_mtp_drafter_test PRIVATE strata_qwen4_one Threads::Threads)
  add_test(NAME qwen4_mtp_drafter_test COMMAND qwen4_mtp_drafter_test "${CMAKE_CURRENT_BINARY_DIR}" "${CMAKE_SOURCE_DIR}/data/one/one-alias.txt" "${CMAKE_SOURCE_DIR}/data/one/one-profile.txt")
  # U-B3b-6, cut by unit Q-REMOVE: the rows of one trunk pass (ple_prev_rows, BatchOps of qwen4_sched_batch.hpp) on a recording TrunkOps.
  add_executable(qwen4_batch_ops_test "${CMAKE_SOURCE_DIR}/tests/one/qwen4_batch_ops_test.cpp")
  target_link_libraries(qwen4_batch_ops_test PRIVATE strata_qwen4_one Threads::Threads)
  add_test(NAME qwen4_batch_ops_test COMMAND qwen4_batch_ops_test)
  # U-B3c-1, cut by unit Q-REMOVE: the pick recorder (qwen4_trace.hpp, header only). The arguments: the tree root (tools/one/clean_check.py) and a scratch folder.
  add_executable(qwen4_picks_test "${CMAKE_SOURCE_DIR}/tests/one/qwen4_picks_test.cpp")
  target_link_libraries(qwen4_picks_test PRIVATE strata_qwen4_one Threads::Threads)
  add_test(NAME qwen4_picks_test COMMAND qwen4_picks_test "${CMAKE_SOURCE_DIR}/.." "${CMAKE_CURRENT_BINARY_DIR}")
endif()

# Unit Q-REMOVE (design page desk/qwen4/plan/e1/ONE-PAGE-CORE-DESIGN.md section 6): the engine strata-qwen4 is the ONE main of the one engine (../one/one_main.cpp) with the Qwen4 family.
# The family sources are the .cu files of this folder; the build gives them in STRATA_QWEN4_CARD_SOURCES. qwen4_family_step.cu defines the 3 symbols that one_main.cpp declares
# (strata_one_family, strata_one_open_reader, strata_one_dev_read). A build with no family source does not link: there is no weak symbol and no default family (one-main.cmake).
# ../core/vmm.cpp holds the virtual memory calls of the expert pool and the KV range of the core (the form of src/inkling2/cuda/CMakeLists.txt). OFF by default.
option(STRATA_QWEN4_MAIN "build strata-qwen4: the one engine main with the Qwen4 family" OFF)
if(STRATA_QWEN4_MAIN)
  # The kernel libraries are compiled for ONE shape (cmake/strata_geometry.cmake). Each Qwen4 shape has a q4_ geometry (q4_lite is the shape of Qwen4-35B-A3B); the default flash_next is
  # not one. open_weights refuses a model of another shape than the build (qwen4_trunk.cuh geometry_ok).
  if(NOT STRATA_GEOMETRY MATCHES "^q4_" AND NOT STRATA_GEOMETRY_FILE)
    message(FATAL_ERROR "strata-qwen4: configure with a q4_ geometry, for example -DSTRATA_GEOMETRY=q4_lite (this configure has the geometry ${STRATA_GEOMETRY})")
  endif()
  find_package(Threads REQUIRED)
  add_executable(strata-qwen4 "${CMAKE_CURRENT_SOURCE_DIR}/../one/one_main.cpp" "${CMAKE_SOURCE_DIR}/src/core/vmm.cpp" ${STRATA_QWEN4_CARD_SOURCES})
  target_include_directories(strata-qwen4 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../one")
  # the card code calls the kernel libraries that the other families link (no second copy); a build with no CUDA has no strata_kernels target (form of src/split/CMakeLists.txt)
  target_link_libraries(strata-qwen4 PRIVATE strata_qwen4_one Threads::Threads $<TARGET_NAME_IF_EXISTS:strata_kernels> $<TARGET_NAME_IF_EXISTS:strata_kernels_cpu>)
endif()
