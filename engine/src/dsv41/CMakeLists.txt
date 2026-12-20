# engine/src/dsv41/CMakeLists.txt - CMake component `dsv41`: strata-dsv41, DeepSeek-V4.1-Flash engine (WP1 of the consolidation)
# Form of engine/src/inkling2/CMakeLists.txt (component `inkling2`). Read only when engine/CMakeLists.txt has the hook and
# STRATA_BUILD_DSV41=ON. Flags: job-build-lanev50.sh:237-241 [C]. The box build must prove that it compiles and links.
if(NOT STRATA_ENABLE_CUDA)
  message(STATUS "dsv41: skipped (STRATA_ENABLE_CUDA is OFF)")
  return()
endif()
include("${CMAKE_CURRENT_SOURCE_DIR}/dsv41-sources.cmake")   # _dsv41_srcs (this folder), _dsv41_extra (engine/), _dsv41_libs
set(_dsv41_root "${CMAKE_SOURCE_DIR}")
set(STRATA_DSV41_CUDA_ARCHS "89" CACHE STRING "CUDA architectures of strata-dsv41 (the lanev50 build: compute_89, sm_89)")
add_executable(strata-dsv41 ${_dsv41_srcs} ${_dsv41_extra})
set_target_properties(strata-dsv41 PROPERTIES CXX_STANDARD 20 CXX_STANDARD_REQUIRED ON CUDA_STANDARD 20
                      CUDA_ARCHITECTURES "${STRATA_DSV41_CUDA_ARCHS}")
# STRATA_VERSION comes from the tree (engine/CMakeLists.txt:13 and :34, 0.1.66), not "0.1.59" of job-build-lanev50.sh:238: the --version text changes.
# DS4_BUILD_ID: ds4_main.cpp:2873-2874 [C] defaults to "unknown"; lanev50 set it per compile. The cache value below sets it for the one tree.
set(STRATA_DSV41_BUILD_ID "one-p1" CACHE STRING "build id printed by strata-dsv41 (DS4_BUILD_ID)")
target_compile_definitions(strata-dsv41 PRIVATE STRATA_DSV41_TQ_CPU=1 STRATA_HAVE_DFLASH2=1 STRATA_NATIVE_EXPERTS=1 STRATA_PREFILL_FUSED=1 STRATA_PREFILL_MMQ=1 STRATA_Q6K_EXPERTS=1 STRATA_VERIFY_MAX_T=8 DS4_BUILD_ID="${STRATA_DSV41_BUILD_ID}")
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/compat")
  target_include_directories(strata-dsv41 BEFORE PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/compat")   # the named debts of compat/COMPAT-MANIFEST.txt
endif()
target_include_directories(strata-dsv41 PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}" "${_dsv41_root}/include" "${_dsv41_root}/third_party/ggml"
                           "${_dsv41_root}/src/prefill" "${_dsv41_root}/third_party/strata-ggml/ggml/include")
target_compile_options(strata-dsv41 PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-march=native -O3 -Wall -Wextra>
  $<$<COMPILE_LANGUAGE:CUDA>:-forward-unknown-to-host-compiler -allow-unsupported-compiler -O3>)
# One main: src/one/one_main.cpp owns the single int main() and mode table (ONE-MAIN-MODES, E5-R4-09).
target_sources(strata-dsv41 PRIVATE "${_dsv41_root}/src/one/one_main.cpp")
include("${CMAKE_CURRENT_SOURCE_DIR}/one_iqk.cmake" OPTIONAL)   # one/gap-laneparts (L12): the library strata_one_iqk (make_p1 rule R-LP1)
if(_dsv41_libs)
  target_link_libraries(strata-dsv41 PRIVATE ${_dsv41_libs})
endif()
find_package(Threads REQUIRED)
target_link_libraries(strata-dsv41 PRIVATE Threads::Threads)
# AOT build (FABLE-PLAN-2040 19.12.2 units A2, AG): cmake -DONE_BUILD_GEN_CMAKE=DIR/one_build.gen.cmake, DIR made by tools/one/one_gen.py. The generated file gives
# the defines (STRATA_ONE_AOT) and the kernel file list. A listed file that is not in the tree stops the configure.
# A fused-path switch (DS4_XQ_PROD, DS4_KVW_FUSE, DS4_TAIL_FUSE) takes its build default from the build row of one_build.gen.h, read by the one reader
# core/one_env.hpp (A2c: no define a switch). The folder of the generated files is an include folder, so one_core.hpp finds one_build.gen.h.
# Not set = the hand build: no build row, every fused-path switch is off unless the environment sets it.
if(ONE_BUILD_GEN_CMAKE)
  include("${ONE_BUILD_GEN_CMAKE}")
  get_filename_component(_one_gen_dir "${ONE_BUILD_GEN_CMAKE}" DIRECTORY)
  target_include_directories(strata-dsv41 PRIVATE "${_one_gen_dir}")
  target_compile_definitions(strata-dsv41 PRIVATE ${ONE_BUILD_DEFINES})
  foreach(_one_f IN LISTS ONE_BUILD_KERNEL_FILES)
    if(NOT EXISTS "${CMAKE_SOURCE_DIR}/${_one_f}")
      message(FATAL_ERROR "ONE_BUILD_KERNEL_FILES: ${_one_f} is not in the tree")
    endif()
  endforeach()
endif()
