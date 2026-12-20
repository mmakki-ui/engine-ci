# dsv41-sources.cmake - the REAL source list of strata-dsv41 in the product tree. WP1 / W4, 29 Nov 2026. ASD-STE100.
# Source of the list: the real fork batch1/m1 ed39ee5, cmake/strata_gpu_engine.cmake:520-529 and :546-555, and the box link.txt of that
# build (desk w2a-out/copy/dsv41-link.txt: 13 objects). wp1_tools.py srccheck compares this file with that link.txt; the 3 extra files are
# in dsv41-sources.plus (the lanev50 link line adds them: job-build-lanev50.sh:37 and :257; ds4_main.cpp:44-46 uses them).
# The ONE files of the stack in src/dsv41 (ds4_one*.hpp) and in src/one/core are headers: they add no compile unit (checked by make_p1.sh).
set(_dsv41_srcs
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_main.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_model.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_kernels.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_vision.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_gguf.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_gguf_cpu.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_iq.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_iq_cpu.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_tq.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_tq_cpu.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_gg_cpu.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/ds4_packinfo.cpp"
)
# compat/src/spec/draft_policy.cpp = the fork file src/spec/draft_policy.cpp, the pair of compat/strata/spec/draft_policy.hpp (make_p1.sh checks the bytes; fix 29 Nov 22:0x)
set(_dsv41_extra
  "${CMAKE_SOURCE_DIR}/src/platform/io_priority.cpp"
  "${CMAKE_SOURCE_DIR}/src/spec/suffix_drafter.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/compat/src/spec/draft_policy.cpp"
  "${CMAKE_SOURCE_DIR}/src/core/vmm.cpp"   # one/B1c (UB-T1): strata::core::VmmRange of the elastic pool (ds4_one_pool.hpp, ds4_model.cu); a link row the fork list did not have
)
# the vendored kernels: the library strata_dsv41_kernels of the fork (strata_gpu_engine.cmake:520-526), built here with the compat folder first
set(_dsv41_vendor
  "${CMAKE_CURRENT_SOURCE_DIR}/vendor/exl3.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/vendor/sampler.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/vendor/moe_win.cu"
  "${CMAKE_CURRENT_SOURCE_DIR}/vendor/exl3_cpu.cpp"
)
if(NOT STRATA_ENABLE_HIP)
  list(APPEND _dsv41_vendor "${CMAKE_CURRENT_SOURCE_DIR}/vendor/exl3_legacy.cu")
endif()
add_library(strata_dsv41_kernels STATIC ${_dsv41_vendor})
target_include_directories(strata_dsv41_kernels BEFORE PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/compat")
target_include_directories(strata_dsv41_kernels PUBLIC "${CMAKE_SOURCE_DIR}/include" ${_strata_gpu_include_directories})
target_link_libraries(strata_dsv41_kernels PUBLIC ${_strata_gpu_runtime_target})
# the link line of the fork (link.txt): strata_prefill, strata_dsv41_kernels, the runtime, the BLAS, strata_kernels_cpu (STRATA_NATIVE_EXPERTS)
set(_dsv41_libs strata_prefill strata_dsv41_kernels ${_strata_gpu_runtime_target} ${_strata_gpu_blas_target})
if(TARGET strata_kernels_cpu)
  list(APPEND _dsv41_libs strata_kernels_cpu)
endif()
# ggml-cpu then ggml-base: the fork link line has ggml/src/libggml-cpu.a and ggml/src/libggml-base.a (w2a-out/copy/dsv41-link.txt);
# ds4_gg_cpu.cpp calls ggml_get_type_traits_cpu, ggml_row_size, ggml_fp32_to_fp16 (dsv41-build-one-2 ld: 50 undefined references). Fix 29 Nov 22:4x.
foreach(_g ggml-cpu ggml-base)
  if(TARGET ${_g})
    list(APPEND _dsv41_libs ${_g})
  endif()
endforeach()
