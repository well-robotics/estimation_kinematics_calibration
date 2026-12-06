# flags.cmake sets a cache entry: this tree takes what the file says now, not what a build tree remembers
unset(LEGGED_NATIVE_FLAGS CACHE)
include(${CMAKE_CURRENT_SOURCE_DIR}/flags.cmake)

# A digest of every C++ source and build file, embedded in the module and written to _gn_build_info.json beside it: a
# run records what it executed, and the loader refuses a module older than the tree (provenance.native_build). Any
# change of these files configures again, so that the digest follows.
file(GLOB_RECURSE LEGGED_CPP_FILES RELATIVE ${PROJECT_SOURCE_DIR} CONFIGURE_DEPENDS
     ${CMAKE_CURRENT_SOURCE_DIR}/*.hpp ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp ${CMAKE_CURRENT_SOURCE_DIR}/*.c
     ${CMAKE_CURRENT_SOURCE_DIR}/*.cmake ${CMAKE_CURRENT_SOURCE_DIR}/CMakeLists.txt)
list(APPEND LEGGED_CPP_FILES CMakeLists.txt)
list(SORT LEGGED_CPP_FILES)
set(_lines "")
foreach(f IN LISTS LEGGED_CPP_FILES)
  file(SHA256 ${PROJECT_SOURCE_DIR}/${f} _h)
  string(APPEND _lines "${f} ${_h}\n")
endforeach()
string(SHA256 LEGGED_CPP_DIGEST "${_lines}")
list(TRANSFORM LEGGED_CPP_FILES PREPEND ${PROJECT_SOURCE_DIR}/ OUTPUT_VARIABLE _paths)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_paths})
# what -march=native resolves to, from GCC (in a fixed width and locale with no terminal, as GCC wraps this list to the
# terminal's width; native/toolchain.py); empty for another compiler or with LEGGED_NATIVE_ARCH OFF
set(LEGGED_NATIVE_TARGET "")
set(LEGGED_MARCH "")
if(LEGGED_NATIVE_ARCH AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  execute_process(COMMAND ${CMAKE_COMMAND} -E env COLUMNS=80 LC_ALL=C ${CMAKE_CXX_COMPILER} -march=native -Q
                  --help=target INPUT_FILE /dev/null OUTPUT_VARIABLE _target ERROR_QUIET)
  string(SHA256 LEGGED_NATIVE_TARGET "${_target}")
  string(REGEX MATCH "-march=[ \t]+([A-Za-z0-9_-]+)" _march "${_target}")
  set(LEGGED_MARCH "${CMAKE_MATCH_1}")
endif()
string(REPLACE ";" " " _flags "${LEGGED_NATIVE_FLAGS}")
# what else reaches the compile line: the flags CMake holds, the build type's, and what it read from the environment
string(TOUPPER "${CMAKE_BUILD_TYPE}" _type)
string(STRIP "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_type}}" LEGGED_CXX_FLAGS)
set(LEGGED_COMPILE_ENVIRONMENT "")
foreach(name IN ITEMS CC CXX CFLAGS CXXFLAGS CPPFLAGS LDFLAGS)
  if(DEFINED ENV{${name}} AND NOT "$ENV{${name}}" STREQUAL "")
    string(APPEND LEGGED_COMPILE_ENVIRONMENT "${name}=$ENV{${name}} ")
  endif()
endforeach()
string(STRIP "${LEGGED_COMPILE_ENVIRONMENT}" LEGGED_COMPILE_ENVIRONMENT)
find_package(Eigen3 REQUIRED NO_MODULE)

# the most contacts a robot here has: the kernel's buffers are sized at compile time
set(LEGGED_MAX_CONTACTS 4 CACHE STRING "The largest number of contacts of the kernel")

# the kernel, with no Python and nothing but Eigen: the module and the driver link this one library, so they run the
# same code
add_library(legged_gn_core STATIC src/chain_qr.cpp src/process_noise.cpp src/hartley.cpp src/bloesch.cpp)
target_include_directories(legged_gn_core PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
                           $<INSTALL_INTERFACE:include>)
set(_legged_warnings $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall;-Wextra>)
target_compile_options(legged_gn_core PRIVATE ${LEGGED_NATIVE_FLAGS} ${_legged_warnings})
target_compile_definitions(legged_gn_core PUBLIC LEGGED_MAX_CONTACTS=${LEGGED_MAX_CONTACTS})
target_compile_definitions(legged_gn_core PRIVATE $<$<NOT:$<CONFIG:Debug>>:NDEBUG>)
target_link_libraries(legged_gn_core PUBLIC Eigen3::Eigen)

# the driver, the kernel's use from C++ and its check that nothing in the loop allocates, and the count of what a
# process allocates, preloaded
add_executable(legged_driver examples/driver.cpp)
target_compile_options(legged_driver PRIVATE ${LEGGED_NATIVE_FLAGS} ${_legged_warnings})
target_link_libraries(legged_driver PRIVATE legged_gn_core ${CMAKE_DL_LIBS})
add_library(legged_malloc_count SHARED tools/malloc_count.c)
target_compile_options(legged_malloc_count PRIVATE ${LEGGED_NATIVE_FLAGS})
target_link_libraries(legged_malloc_count PRIVATE ${CMAKE_DL_LIBS})

# a build for a robot (cmake -DLEGGED_BUILD_PYTHON=OFF, then cmake --install): the library, its headers and the driver
if(NOT LEGGED_BUILD_PYTHON)
  install(TARGETS legged_gn_core EXPORT legged_gn ARCHIVE DESTINATION lib)
  install(DIRECTORY include/legged DESTINATION include)
  install(EXPORT legged_gn FILE legged_gnTargets.cmake NAMESPACE legged:: DESTINATION lib/cmake/legged_gn)
  install(TARGETS legged_driver legged_malloc_count RUNTIME DESTINATION bin LIBRARY DESTINATION lib)
endif()

if(LEGGED_BUILD_PYTHON)
  find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module)
  execute_process(COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
                  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
  find_package(nanobind CONFIG REQUIRED)
  nanobind_add_module(_gn NB_STATIC bindings/gn_module.cpp)
  target_compile_options(_gn PRIVATE ${LEGGED_NATIVE_FLAGS} ${_legged_warnings})
  target_compile_definitions(_gn PRIVATE $<$<NOT:$<CONFIG:Debug>>:NDEBUG>)
  target_link_libraries(_gn PRIVATE legged_gn_core)
  set(_compiler "${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION}")
  # JSON-encode strings so quotes or backslashes in build flags or env vars produce valid C++ and JSON literals
  set(_info "{}")
  foreach(_kv IN ITEMS
      "cpp_digest|${LEGGED_CPP_DIGEST}" "native_target_sha256|${LEGGED_NATIVE_TARGET}"
      "march|${LEGGED_MARCH}" "flags|${_flags}" "cxx_flags|${LEGGED_CXX_FLAGS}"
      "compile_environment|${LEGGED_COMPILE_ENVIRONMENT}" "compiler|${_compiler}"
      "nanobind|${nanobind_VERSION}" "eigen|${Eigen3_VERSION}")
    string(FIND "${_kv}" "|" _sep)
    string(SUBSTRING "${_kv}" 0 ${_sep} _key)
    math(EXPR _vstart "${_sep} + 1")
    string(SUBSTRING "${_kv}" ${_vstart} -1 _val)
    string(REPLACE "\\" "\\\\" _esc "${_val}")
    string(REPLACE "\"" "\\\"" _esc "${_esc}")
    string(JSON _info SET "${_info}" "${_key}" "\"${_esc}\"")
    string(TOUPPER "${_key}" _ukey)
    set(_c_${_ukey} "${_esc}")
  endforeach()
  string(JSON _info SET "${_info}" "max_contacts" "${LEGGED_MAX_CONTACTS}")
  target_compile_definitions(_gn PRIVATE
    LEGGED_CPP_DIGEST="${_c_CPP_DIGEST}"
    LEGGED_NATIVE_TARGET="${_c_NATIVE_TARGET_SHA256}"
    LEGGED_MARCH="${_c_MARCH}"
    LEGGED_FLAGS="${_c_FLAGS}"
    LEGGED_CXX_FLAGS="${_c_CXX_FLAGS}"
    LEGGED_COMPILE_ENVIRONMENT="${_c_COMPILE_ENVIRONMENT}"
    LEGGED_COMPILER="${_c_COMPILER}"
    LEGGED_NANOBIND="${_c_NANOBIND}")
  install(TARGETS _gn LIBRARY DESTINATION legged_estimation/inference)
  install(TARGETS legged_driver RUNTIME DESTINATION legged_estimation/inference)
  install(TARGETS legged_malloc_count LIBRARY DESTINATION legged_estimation/inference)
  # the same facts as JSON, readable without loading the module (provenance.native_build)
  file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/_gn_build_info.json "${_info}\n")
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/_gn_build_info.json DESTINATION legged_estimation/inference)
  # bundle configs and open-source robot models (URDF + YAML, without visual meshes) for wheel installs
  install(DIRECTORY ${PROJECT_SOURCE_DIR}/configs DESTINATION legged_estimation/_share)
  install(DIRECTORY ${PROJECT_SOURCE_DIR}/robots/b1 ${PROJECT_SOURCE_DIR}/robots/g1_29dof
          DESTINATION legged_estimation/_share/robots
          PATTERN "*.STL" EXCLUDE PATTERN "*.obj" EXCLUDE PATTERN "mjcf" EXCLUDE PATTERN "meshes" EXCLUDE)
endif()
