# engine/src/one/one-main.cmake (the name CMakeLists.txt is refused by clean_check dup rule E14; same form as dsv41-sources.cmake) - CMake component `one`: strata-one, the ONE main of the ONE ENGINE (step E2, unit MAIN). ASD-STE100.
# Form of engine/src/qwen4/CMakeLists.txt. Read only when engine/CMakeLists.txt has the hook (the line below) and STRATA_BUILD_ONE=ON. OFF by default.
#   option(STRATA_BUILD_ONE "Build strata-one: the one engine main with ONE family" OFF)
#   if(STRATA_BUILD_ONE AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/one/one-main.cmake")
#     include(src/one/one-main.cmake)   # check the include form (paths relative to engine/) when the hook is added: open item 6.2 of E2-MAIN-r0.md
#   endif()
# The hook in engine/CMakeLists.txt is owed to the unit that owns that file (this unit may not write it).
# A build links ONE family (design page section 1: no registry, no selection at run time). The family gives its source files in STRATA_ONE_FAMILY_SOURCES.
# They define the 3 symbols that one_main.cpp declares: strata_one_family, strata_one_open_reader, strata_one_dev_read. A build with no family source does not link:
# there is no weak symbol and no default family.
# The host build of the unit (no CUDA, no card) is the test engine/tests/one/e2/MAIN.sh: it links one_main.cpp with the test family engine/tests/one/e2/toy_family.hpp.
add_library(strata_one_main_deps INTERFACE)
target_include_directories(strata_one_main_deps INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/.." "${CMAKE_SOURCE_DIR}/include")
target_link_libraries(strata_one_main_deps INTERFACE strata_artifact)

option(STRATA_ONE_MAIN "build the strata-one engine main (needs STRATA_ONE_FAMILY_SOURCES)" OFF)
if(STRATA_ONE_MAIN)
  find_package(Threads REQUIRED)
  if(NOT STRATA_ONE_FAMILY_SOURCES)
    message(FATAL_ERROR "STRATA_ONE_MAIN=ON needs STRATA_ONE_FAMILY_SOURCES: the source files of the ONE family of this build (strata_one_family, strata_one_open_reader, strata_one_dev_read)")
  endif()
  add_executable(strata-one "${CMAKE_CURRENT_SOURCE_DIR}/one_main.cpp" ${STRATA_ONE_FAMILY_SOURCES})
  target_link_libraries(strata-one PRIVATE strata_one_main_deps Threads::Threads)
endif()
# VmmPool (core/one_vmm_pool.hpp, called by one_main.cpp when the family gives experts) needs the virtual memory calls of strata::core (engine/src/core/vmm.cpp, CUDA).
# UNVERIFIED: no CMake line in this tree names that file; the CUDA build of the family must link it. The host test MAIN.sh defines the calls as 'not available'.
