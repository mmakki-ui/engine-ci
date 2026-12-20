# src/dsv41/one_iqk.cmake - one/gap-laneparts (L12). ASD-STE100. The iqk rows of ik_llama.cpp 7c00f87 (third_party/ik-iqk) in their own library:
# only these 3 units see the ik ggml.h. Read by CMakeLists.txt before the link of _dsv41_libs (ggml_abort of the iqk units comes from the ggml
# base library). The rows run only with STRATA_ONE_LANE_IQK=1.
add_library(strata_one_iqk STATIC "${_dsv41_root}/src/one/fmt/iqk/rows_iqk_bridge.cpp"
            "${_dsv41_root}/third_party/ik-iqk/ggml/src/iqk/iqk_gemm_iquants.cpp" "${_dsv41_root}/third_party/ik-iqk/ggml/src/iqk/iqk_gemm_1bit.cpp")
set_target_properties(strata_one_iqk PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(strata_one_iqk PRIVATE IQK_IMPLEMENT GGML_USE_IQK_MULMAT)
target_include_directories(strata_one_iqk BEFORE PRIVATE "${_dsv41_root}/third_party/ik-iqk/shim" "${_dsv41_root}/third_party/ik-iqk/ggml/src"
                           "${_dsv41_root}/third_party/ik-iqk/ggml/src/iqk" "${_dsv41_root}/third_party/ik-iqk/ggml/include")
target_compile_options(strata_one_iqk PRIVATE -march=native -O3)
target_link_libraries(strata-dsv41 PRIVATE strata_one_iqk)
