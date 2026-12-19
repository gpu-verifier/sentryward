cmake_minimum_required(VERSION 3.27)

project(sentryward LANGUAGES CXX)
find_package(Threads REQUIRED)

set(SENTRYWARD_ASSUMPTION_DEFAULTS "${CMAKE_CURRENT_SOURCE_DIR}/config/default-assumptions.json")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${SENTRYWARD_ASSUMPTION_DEFAULTS}")
file(READ "${SENTRYWARD_ASSUMPTION_DEFAULTS}" SENTRYWARD_ASSUMPTION_DEFAULTS_JSON)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/config/assumption-pool.json")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/config/assumption-pool.json" SENTRYWARD_ASSUMPTION_POOL_JSON)
configure_file(cpp/include/sentryward/algorithm/source_ir/default_assumptions.h.in
  generated/sentryward/algorithm/source_ir/default_assumptions.h @ONLY)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build configuration" FORCE)
endif()

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/checks.cmake")
  option(SENTRYWARD_BUILD_TESTS "Build the C++ correctness tests (requires tests/cmake/checks.cmake)" OFF)
else()
  if(SENTRYWARD_BUILD_TESTS)
    message(WARNING "tests/cmake/checks.cmake not found; ignoring SENTRYWARD_BUILD_TESTS=ON.")
  endif()
  unset(SENTRYWARD_BUILD_TESTS CACHE)
  set(SENTRYWARD_BUILD_TESTS OFF)
endif()
option(SENTRYWARD_WARNINGS_AS_ERRORS "Treat C++ warnings as errors" OFF)
option(SENTRYWARD_ENABLE_SANITIZERS "Enable address and undefined sanitizers" OFF)
option(SENTRYWARD_WITH_Z3 "Link Z3 for the symbolic address model's SMT layer" ON)
# Default allocator: link jemalloc as the process allocator
# (malloc/free and hence operator new/delete), with the glibc-specific malloc_trim/mallinfo2
# calls answered by jemalloc (cpp/src/frontend/ptx/jemalloc_glue.cpp). Requires libjemalloc;
# configure with -DSENTRYWARD_LINK_JEMALLOC=OFF to build with the glibc allocator instead.
# The glue relies on glibc's malloc.h (mallinfo2), so the default is on for Linux only.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(SENTRYWARD_LINK_JEMALLOC_DEFAULT ON)
else()
  set(SENTRYWARD_LINK_JEMALLOC_DEFAULT OFF)
endif()
option(SENTRYWARD_LINK_JEMALLOC "Link jemalloc as the allocator (default on Linux)" ${SENTRYWARD_LINK_JEMALLOC_DEFAULT})

find_package(OpenSSL REQUIRED COMPONENTS Crypto)

# Header-only third-party libraries, as SYSTEM include directories.
add_library(sentryward_json INTERFACE)
add_library(sentryward::json ALIAS sentryward_json)
target_include_directories(sentryward_json SYSTEM INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/vendor/nlohmann_json/single_include)
find_path(SENTRYWARD_BOOST_INCLUDE_DIR boost/multiprecision/cpp_int.hpp
  HINTS ${CMAKE_CURRENT_SOURCE_DIR}/build/native-deps/boost/usr/include REQUIRED)
add_library(sentryward_boost INTERFACE)
add_library(sentryward::boost ALIAS sentryward_boost)
target_include_directories(sentryward_boost SYSTEM INTERFACE ${SENTRYWARD_BOOST_INCLUDE_DIR})

# The project's warning flags, linked PRIVATE by every target except the equivalence comparison
# (sentryward_reference_guided), which builds without them.
add_library(sentryward_warnings INTERFACE)
if(MSVC)
  target_compile_options(sentryward_warnings INTERFACE /W4 $<$<BOOL:${SENTRYWARD_WARNINGS_AS_ERRORS}>:/WX>)
else()
  target_compile_options(sentryward_warnings INTERFACE -Wall -Wextra -Wpedantic
    $<$<BOOL:${SENTRYWARD_WARNINGS_AS_ERRORS}>:-Werror>)
endif()

# Project-wide utilities (namespace sentryward): every other library links it.
add_library(sentryward_support STATIC
  cpp/src/support/heap.cpp
  cpp/src/support/sha256.cpp
)
add_library(sentryward::support ALIAS sentryward_support)
target_include_directories(sentryward_support PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/cpp/include)
target_compile_features(sentryward_support PUBLIC cxx_std_20)
target_link_libraries(sentryward_support PUBLIC Threads::Threads PRIVATE OpenSSL::Crypto sentryward_warnings)
# The sanitizers reach every target through sentryward_support.
if(SENTRYWARD_ENABLE_SANITIZERS)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    target_compile_options(sentryward_support PUBLIC
      -fsanitize=address,undefined
      -fno-omit-frame-pointer
    )
    target_link_options(sentryward_support PUBLIC
      -fsanitize=address,undefined
      -fno-omit-frame-pointer
    )
  else()
    message(FATAL_ERROR "SENTRYWARD_ENABLE_SANITIZERS requires Clang or GCC")
  endif()
endif()

add_library(sentryward_algorithm STATIC
  cpp/src/analysis/family_relation_query.cpp
  cpp/src/memory/family_access.cpp
  cpp/src/checker/family_memory_checker.cpp
  cpp/src/checker/cross_unit_races.cpp
  cpp/src/memory/family_conflict_order.cpp
  cpp/src/analysis/family_hb_reachability.cpp
  cpp/src/diagnostics/scoped_deadline.cpp
  cpp/src/source_ir/diagnostic.cpp
  cpp/src/source_ir/builder.cpp
  cpp/src/source_ir/initialization_recovery.cpp
  cpp/src/source_ir/ptx_assumptions.cpp
  cpp/src/source_ir/unobserved_synchronization.cpp
  cpp/src/source_ir/validator.cpp
  cpp/src/event_ir/dag.cpp
  cpp/src/event_ir/lowering.cpp
  cpp/src/event_ir/origin_map.cpp
  cpp/src/event_ir/program.cpp
  cpp/src/semantics/barrier_state.cpp
  cpp/src/semantics/collective_state.cpp
  cpp/src/semantics/reference_trace.cpp
  cpp/src/semantics/simulator.cpp
  cpp/src/solver/dinic.cpp
  cpp/src/solver/minimum_weight_ideal.cpp
  cpp/src/analysis/phase_database.cpp
  cpp/src/analysis/phase_algebra.cpp
  cpp/src/analysis/phase_boundary.cpp
  cpp/src/analysis/happens_before_graph.cpp
  cpp/src/analysis/trace_order.cpp
  cpp/src/analysis/reachability.cpp
  cpp/src/analysis/parallel_reachability.cpp
  cpp/src/analysis/shared_reachability_index.cpp
  cpp/src/analysis/hb_reachability.cpp
  cpp/src/analysis/compact_hb_reachability.cpp
  cpp/src/analysis/wait_checker.cpp
  cpp/src/analysis/wait_reachability_batch.cpp
  cpp/src/analysis/lifecycle_checker.cpp
  cpp/src/memory/unordered_access_pairs.cpp
  cpp/src/memory/access.cpp
  cpp/src/memory/symbolic_address_model.cpp
  cpp/src/memory/constant_address_model.cpp
  cpp/src/memory/constant_address_candidates.cpp
  cpp/src/memory/conflict_order.cpp
  cpp/src/checker/wellsync_checker.cpp
  cpp/src/checker/memory_race_checker.cpp
  cpp/src/checker/duplicate_tma_stores.cpp
  cpp/src/checker/same_value_writes.cpp
  cpp/src/checker/verifier.cpp
)
add_library(sentryward::algorithm ALIAS sentryward_algorithm)
target_link_libraries(sentryward_algorithm PUBLIC sentryward::support sentryward::json PRIVATE sentryward_warnings)

# Layer 2 of the symbolic address model uses the Z3 C++ API. A matching-
# architecture z3-solver Python wheel also ships z3/include and z3/lib.
if(SENTRYWARD_WITH_Z3)
  find_path(SENTRYWARD_Z3_INCLUDE_DIR z3++.h
    HINTS ${CMAKE_CURRENT_SOURCE_DIR}/build/native-deps/z3/include)
  find_library(SENTRYWARD_Z3_LIBRARY NAMES z3 libz3
    HINTS ${CMAKE_CURRENT_SOURCE_DIR}/build/native-deps/z3/lib)
  if(NOT SENTRYWARD_Z3_INCLUDE_DIR OR NOT SENTRYWARD_Z3_LIBRARY)
    message(FATAL_ERROR "Z3 not found. Set SENTRYWARD_Z3_INCLUDE_DIR and SENTRYWARD_Z3_LIBRARY, "
      "or configure with -DSENTRYWARD_WITH_Z3=OFF (symbolic offsets then stay unresolved).")
  endif()
  target_sources(sentryward_algorithm PRIVATE cpp/src/memory/address_solver_z3.cpp)
  target_include_directories(sentryward_algorithm SYSTEM PRIVATE ${SENTRYWARD_Z3_INCLUDE_DIR})
  target_link_libraries(sentryward_algorithm PRIVATE ${SENTRYWARD_Z3_LIBRARY})
else()
  target_sources(sentryward_algorithm PRIVATE cpp/src/memory/address_solver_none.cpp)
endif()

target_include_directories(sentryward_algorithm PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)

# Source artifact decoding and report rendering.
add_library(sentryward_io STATIC
  cpp/src/io/source_json.cpp
  cpp/src/io/source_storage.cpp
  cpp/src/io/report.cpp
)
target_link_libraries(sentryward_io PUBLIC sentryward::algorithm sentryward::json PRIVATE sentryward_warnings)

# The verification pipeline driver (AnalyzeSourceArtifact).
add_library(sentryward_pipeline STATIC
  cpp/src/pipeline/pipeline.cpp
)
target_link_libraries(sentryward_pipeline PUBLIC sentryward_io PRIVATE sentryward_warnings)

add_library(sentryward_value_ir STATIC
  cpp/src/value_ir/type.cpp
  cpp/src/value_ir/operations.cpp
  cpp/src/value_ir/native_matrix.cpp
  cpp/src/value_ir/ptx_operation.cpp
  cpp/src/value_ir/mma_descriptor.cpp
  cpp/src/value_ir/graph.cpp
 )

add_library(sentryward::value_ir ALIAS sentryward_value_ir)
target_link_libraries(sentryward_value_ir PUBLIC sentryward::support sentryward::json PRIVATE sentryward_warnings)

add_library(sentryward_scalar_fold STATIC
  cpp/src/scalar_fold/graph.cpp
  cpp/src/scalar_fold/consolidate_outputs.cpp
  cpp/src/scalar_fold/reduction_builder.cpp
)
target_link_libraries(sentryward_scalar_fold PUBLIC sentryward::support PRIVATE sentryward_warnings)

add_library(sentryward_equivalence STATIC
  cpp/src/equivalence/egraph.cpp
  cpp/src/equivalence/constant_values.cpp
  cpp/src/equivalence/conversion_uses.cpp
  cpp/src/equivalence/numeric_semantics.cpp
  cpp/src/equivalence/polynomial_certificate.cpp
  cpp/src/equivalence/integer_interval.cpp
  cpp/src/equivalence/bounded_linear_reduction.cpp
  cpp/src/equivalence/epoch_work_allowance.cpp
  cpp/src/equivalence/bounded_index_translation.cpp
  cpp/src/equivalence/moment_certificate.cpp
  cpp/src/equivalence/lexical_scope.cpp
)
target_link_libraries(sentryward_equivalence PUBLIC sentryward_scalar_fold sentryward::boost PRIVATE sentryward_warnings)

add_library(sentryward_value_analysis STATIC
  cpp/src/value_analysis/real_expression_builder.cpp
  cpp/src/value_analysis/scalar_fold_lowering.cpp
  cpp/src/value_analysis/passes.cpp
  cpp/src/value_analysis/view_normalization.cpp
  cpp/src/value_analysis/indexed_source.cpp
  cpp/src/value_analysis/memory_elimination.cpp
 )
add_library(sentryward::value_analysis ALIAS sentryward_value_analysis)
target_link_libraries(sentryward_value_analysis PUBLIC sentryward_equivalence sentryward::value_ir sentryward::algorithm
  PRIVATE sentryward_warnings)

add_library(sentryward_reference_guided STATIC
  cpp/src/reference_guided/comparison.cpp
  cpp/src/reference_guided/production.cpp
  cpp/src/reference_guided/output_alignment.cpp)
target_include_directories(sentryward_reference_guided PRIVATE cpp/src/reference_guided)
target_link_libraries(sentryward_reference_guided PUBLIC sentryward::value_analysis sentryward::json)

# PTX syntax/semantic decoding is independent of Python and graph verification.
add_library(sentryward_ptx STATIC
  cpp/src/frontend/ptx/parser.cpp
  cpp/src/frontend/ptx/semantics.cpp
  cpp/src/frontend/ptx/operands.cpp
  cpp/src/frontend/ptx/config.cpp
  cpp/src/frontend/ptx/public_input_parse.cpp
  cpp/src/frontend/ptx/public_input_normalize.cpp
  cpp/src/frontend/ptx/public_input_inference.cpp
  cpp/src/frontend/ptx/public_input_memory.cpp
  cpp/src/frontend/ptx/execution.cpp
  cpp/src/frontend/ptx/execution_records.cpp
  cpp/src/frontend/ptx/shared_execution.cpp
  cpp/src/frontend/ptx/unit_facts.cpp
  cpp/src/frontend/ptx/unit_frame.cpp
  cpp/src/frontend/ptx/unit_classes.cpp
  cpp/src/frontend/ptx/query_log.cpp
  cpp/src/frontend/ptx/tensor_maps.cpp
  cpp/src/frontend/ptx/layouts.cpp
  cpp/src/frontend/ptx/known_bits.cpp
  cpp/src/frontend/ptx/tmem_lifetime.cpp
  cpp/src/frontend/ptx/resources.cpp
  cpp/src/frontend/ptx/slot_resolver.cpp
  cpp/src/frontend/ptx/matrix.cpp
  cpp/src/frontend/ptx/refinement.cpp
  cpp/src/frontend/ptx/lowering.cpp
  cpp/src/frontend/ptx/value_ir.cpp
  cpp/src/frontend/ptx/branch_scope_capture.cpp
  cpp/src/frontend/ptx/readonly_origin.cpp
  cpp/src/frontend/ptx/rounded_sign.cpp
  cpp/src/frontend/ptx/address_expression.cpp
  cpp/src/frontend/ptx/semantic_program.cpp
  cpp/src/frontend/ptx/serialization.cpp
  cpp/src/frontend/ptx/selector_patterns.cpp
  cpp/src/frontend/ptx/group2_lifetime.cpp)
target_link_libraries(sentryward_ptx PUBLIC sentryward_io sentryward::value_analysis sentryward::json sentryward::boost
  PRIVATE sentryward_warnings)
add_executable(sentryward-ptx cpp/src/frontend/ptx/run.cpp)
target_include_directories(sentryward-ptx PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(sentryward-ptx PRIVATE sentryward_ptx sentryward_pipeline sentryward::value_analysis sentryward_reference_guided
  sentryward_warnings)
if(SENTRYWARD_LINK_JEMALLOC)
  find_library(SENTRYWARD_JEMALLOC_LIBRARY NAMES jemalloc libjemalloc.so.2 REQUIRED)
  target_sources(sentryward-ptx PRIVATE cpp/src/frontend/ptx/jemalloc_glue.cpp)
  target_link_libraries(sentryward-ptx PRIVATE -Wl,--no-as-needed ${SENTRYWARD_JEMALLOC_LIBRARY} -Wl,--as-needed)
endif()

# Python wheels (scikit-build-core) carry the verifier and configuration
# inside the package; sentryward/_paths.py resolves them there.
if(SKBUILD)
  install(TARGETS sentryward-ptx
    RUNTIME DESTINATION sentryward/_native)
  install(FILES config/default-assumptions.json config/assumption-pool.json config/result-categories.json
    DESTINATION sentryward/_config)
endif()

if(SENTRYWARD_BUILD_TESTS)
  include(tests/cmake/checks.cmake)
endif()
