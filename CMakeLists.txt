cmake_minimum_required(VERSION 3.24)
project(behavior_benchx LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(BBX_BUILD_OCEAN "Build C Drive simulator extension" ON)
option(BBX_BUILD_TORCH "Build PyTorch C++20/CUDA extension (_C)" ON)
option(BBX_DEBUG "Enable AddressSanitizer and debug symbols" OFF)

if(DEFINED ENV{NO_OCEAN} AND "$ENV{NO_OCEAN}" STREQUAL "1")
  set(BBX_BUILD_OCEAN OFF)
endif()
if(DEFINED ENV{NO_TRAIN} AND "$ENV{NO_TRAIN}" STREQUAL "1")
  set(BBX_BUILD_TORCH OFF)
endif()
if(DEFINED ENV{DEBUG} AND "$ENV{DEBUG}" STREQUAL "1")
  set(BBX_DEBUG ON)
endif()

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module NumPy)
find_package(OpenMP)

# ------------------------------------------------------------------------------
# Helper: ensure native third-party C assets (inih-r63, raylib-6.2) are present
# ------------------------------------------------------------------------------
function(bbx_ensure_inih OUT_DIR)
  set(_inih_dir "${CMAKE_SOURCE_DIR}/inih-r63")
  if(NOT EXISTS "${_inih_dir}/ini.c" OR NOT EXISTS "${_inih_dir}/ini.h")
    set(_inih_dir "${CMAKE_BINARY_DIR}/deps/inih-r63")
    if(NOT EXISTS "${_inih_dir}/ini.c")
      file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/deps")
      set(_archive "${CMAKE_BINARY_DIR}/deps/inih-r63.tar.gz")
      message(STATUS "Downloading inih-r63...")
      file(DOWNLOAD
        "https://github.com/benhoyt/inih/archive/refs/tags/r63.tar.gz"
        "${_archive}"
        SHOW_PROGRESS
        STATUS _dl_status
      )
      list(GET _dl_status 0 _dl_code)
      if(NOT _dl_code EQUAL 0)
        message(FATAL_ERROR "Failed to download inih-r63: ${_dl_status}")
      endif()
      file(ARCHIVE_EXTRACT INPUT "${_archive}" DESTINATION "${CMAKE_BINARY_DIR}/deps")
      file(REMOVE "${_archive}")
    endif()
  endif()
  set(${OUT_DIR} "${_inih_dir}" PARENT_SCOPE)
endfunction()

function(bbx_ensure_raylib OUT_DIR)
  if(APPLE)
    set(_rl_name "raylib-6.2_macos")
  elseif(UNIX)
    set(_rl_name "raylib-6.2_linux_amd64")
  else()
    message(FATAL_ERROR "Unsupported system for raylib 6.2: ${CMAKE_SYSTEM_NAME}")
  endif()

  set(_rl_dir "${CMAKE_SOURCE_DIR}/${_rl_name}")
  if(NOT EXISTS "${_rl_dir}/lib/libraylib.a")
    set(_rl_dir "${CMAKE_BINARY_DIR}/deps/${_rl_name}")
    if(NOT EXISTS "${_rl_dir}/lib/libraylib.a")
      file(MAKE_DIRECTORY "${CMAKE_BINARY_DIR}/deps")
      set(_archive "${CMAKE_BINARY_DIR}/deps/${_rl_name}.tar.gz")
      message(STATUS "Downloading ${_rl_name}...")
      file(DOWNLOAD
        "https://github.com/raysan5/raylib/releases/download/6.2/${_rl_name}.tar.gz"
        "${_archive}"
        SHOW_PROGRESS
        STATUS _dl_status
      )
      list(GET _dl_status 0 _dl_code)
      if(NOT _dl_code EQUAL 0)
        message(FATAL_ERROR "Failed to download ${_rl_name}: ${_dl_status}")
      endif()
      file(ARCHIVE_EXTRACT INPUT "${_archive}" DESTINATION "${CMAKE_BINARY_DIR}/deps")
      file(REMOVE "${_archive}")
    endif()
  endif()
  if(NOT EXISTS "${_rl_dir}/include/rlights.h")
    file(DOWNLOAD
      "https://raw.githubusercontent.com/raysan5/raylib/02566453880e06bec97f5b8160fa6fe1e98397ca/examples/shaders/rlights.h"
      "${_rl_dir}/include/rlights.h"
      STATUS _rl_status
    )
    list(GET _rl_status 0 _rl_code)
    if(NOT _rl_code EQUAL 0)
      message(FATAL_ERROR "Failed to download pinned rlights.h: ${_rl_status}")
    endif()
  endif()
  set(${OUT_DIR} "${_rl_dir}" PARENT_SCOPE)
endfunction()

# Collect anonymous prefix-map flags so build-host paths never leak into .so binaries
set(BBX_PREFIX_MAP_FLAGS
  "-ffile-prefix-map=${CMAKE_SOURCE_DIR}=."
  "-fdebug-prefix-map=${CMAKE_SOURCE_DIR}=."
  "-fmacro-prefix-map=${CMAKE_SOURCE_DIR}=."
  "-ffile-prefix-map=${CMAKE_BINARY_DIR}=build"
  "-fdebug-prefix-map=${CMAKE_BINARY_DIR}=build"
  "-fmacro-prefix-map=${CMAKE_BINARY_DIR}=build"
)
if(Python_INCLUDE_DIRS)
  foreach(_py_inc IN LISTS Python_INCLUDE_DIRS)
    list(APPEND BBX_PREFIX_MAP_FLAGS
      "-ffile-prefix-map=${_py_inc}=python/include"
      "-fdebug-prefix-map=${_py_inc}=python/include"
      "-fmacro-prefix-map=${_py_inc}=python/include"
    )
  endforeach()
endif()
if(Python_NumPy_INCLUDE_DIRS)
  foreach(_np_inc IN LISTS Python_NumPy_INCLUDE_DIRS)
    list(APPEND BBX_PREFIX_MAP_FLAGS
      "-ffile-prefix-map=${_np_inc}=numpy/include"
      "-fdebug-prefix-map=${_np_inc}=numpy/include"
      "-fmacro-prefix-map=${_np_inc}=numpy/include"
    )
  endforeach()
endif()

# ------------------------------------------------------------------------------
# Target 1: pufferlib.ocean.drive.binding (C + NumPy + OpenMP + Raylib 6.2 + inih)
# ------------------------------------------------------------------------------
if(BBX_BUILD_OCEAN)
  bbx_ensure_inih(BBX_INIH_DIR)
  bbx_ensure_raylib(BBX_RAYLIB_DIR)

  Python_add_library(drive_binding MODULE WITH_SOABI
    csrc/ocean/drive/binding.c
    "${BBX_INIH_DIR}/ini.c"
  )
  set_target_properties(drive_binding PROPERTIES OUTPUT_NAME "binding")

  target_include_directories(drive_binding PRIVATE
    "${Python_NumPy_INCLUDE_DIRS}"
    "${BBX_RAYLIB_DIR}/include"
    "${BBX_INIH_DIR}"
    "${CMAKE_SOURCE_DIR}/csrc/extensions"
    "${CMAKE_SOURCE_DIR}/csrc/ocean"
  )

  set(BBX_INI_CFG_H "${CMAKE_BINARY_DIR}/bbx_ini_config.h")
  file(WRITE "${BBX_INI_CFG_H}"
    "#ifndef INI_START_COMMENT_PREFIXES\n"
    "#define INI_START_COMMENT_PREFIXES \"#\"\n"
    "#endif\n"
    "#ifndef INI_INLINE_COMMENT_PREFIXES\n"
    "#define INI_INLINE_COMMENT_PREFIXES \"#\"\n"
    "#endif\n"
  )

  target_compile_definitions(drive_binding PRIVATE
    NPY_NO_DEPRECATED_API=NPY_1_7_API_VERSION
    PLATFORM_DESKTOP
  )
  target_compile_options(drive_binding PRIVATE -include "${BBX_INI_CFG_H}" ${BBX_PREFIX_MAP_FLAGS})

  if(BBX_DEBUG)
    target_compile_options(drive_binding PRIVATE
      -O0 -g -fno-omit-frame-pointer
      -fsanitize=address,undefined,bounds,pointer-overflow,leak
    )
    target_link_options(drive_binding PRIVATE
      -g -fsanitize=address,undefined,bounds,pointer-overflow,leak
    )
  else()
    target_compile_options(drive_binding PRIVATE -O3 -ffp-contract=off -flto)
    target_link_options(drive_binding PRIVATE -O3 -flto)
  endif()

  if(UNIX AND NOT APPLE)
    target_compile_options(drive_binding PRIVATE
      -Wno-alloc-size-larger-than
      -Wno-implicit-function-declaration
      -fmax-errors=3
    )
    target_link_options(drive_binding PRIVATE -fwrapv -Wl,-Bsymbolic-functions)
    target_link_libraries(drive_binding PRIVATE "${BBX_RAYLIB_DIR}/lib/libraylib.a" m)
    find_library(BBX_X11_LIB NAMES X11 libX11.so.6)
    if(BBX_X11_LIB)
      target_link_libraries(drive_binding PRIVATE "${BBX_X11_LIB}")
    endif()
    if(OpenMP_C_FOUND)
      target_link_libraries(drive_binding PRIVATE OpenMP::OpenMP_C)
    endif()
  elseif(APPLE)
    target_compile_options(drive_binding PRIVATE
      -Wno-error=int-conversion
      -Wno-error=incompatible-function-pointer-types
      -Wno-error=implicit-function-declaration
    )
    target_link_options(drive_binding PRIVATE -fwrapv)
    target_link_libraries(drive_binding PRIVATE
      "${BBX_RAYLIB_DIR}/lib/libraylib.a"
      "-framework Cocoa"
      "-framework OpenGL"
      "-framework IOKit"
    )
  endif()

  install(TARGETS drive_binding LIBRARY DESTINATION pufferlib/ocean/drive)
endif()

# ------------------------------------------------------------------------------
# Target 2: pufferlib._C (PyTorch C++20 + CUDA TORCH_LIBRARY extension)
# ------------------------------------------------------------------------------
if(BBX_BUILD_TORCH)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE BBX_TORCH_CMAKE_PREFIX
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE BBX_TORCH_PREFIX_RC
  )
  if(NOT BBX_TORCH_PREFIX_RC EQUAL 0 OR NOT BBX_TORCH_CMAKE_PREFIX)
    message(FATAL_ERROR "Failed to locate torch.utils.cmake_prefix_path using ${Python_EXECUTABLE}")
  endif()
  list(APPEND CMAKE_PREFIX_PATH "${BBX_TORCH_CMAKE_PREFIX}")

  include(CheckLanguage)
  check_language(CUDA)
  set(BBX_HAS_CUDA OFF)
  if(CMAKE_CUDA_COMPILER)
    if(NOT DEFINED ENV{TORCH_CUDA_ARCH_LIST})
      set(ENV{TORCH_CUDA_ARCH_LIST} "8.0;8.6;8.9;9.0")
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    set(BBX_HAS_CUDA ON)
  endif()

  find_package(Torch REQUIRED)
  find_library(TORCH_PYTHON_LIBRARY torch_python PATHS "${TORCH_INSTALL_PREFIX}/lib" REQUIRED)

  set(BBX_TORCH_SOURCES csrc/extensions/pufferlib.cpp)
  if(BBX_HAS_CUDA)
    list(APPEND BBX_TORCH_SOURCES
      csrc/extensions/cuda/pufferlib.cu
      csrc/extensions/cuda/smart_ops.cu
      csrc/extensions/cuda/wosac_ops.cu
    )
  endif()

  Python_add_library(_C MODULE WITH_SOABI ${BBX_TORCH_SOURCES})
  set_target_properties(_C PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
  )
  if(BBX_HAS_CUDA)
    set_target_properties(_C PROPERTIES
      CUDA_STANDARD 20
      CUDA_STANDARD_REQUIRED ON
      CUDA_ARCHITECTURES OFF
    )
  endif()

  target_include_directories(_C PRIVATE ${TORCH_INCLUDE_DIRS})
  target_link_libraries(_C PRIVATE ${TORCH_LIBRARIES} "${TORCH_PYTHON_LIBRARY}")
  if(UNIX AND NOT APPLE AND OpenMP_CXX_FOUND)
    separate_arguments(_bbx_omp_cxx_flags UNIX_COMMAND "${OpenMP_CXX_FLAGS}")
    target_compile_options(_C PRIVATE $<$<COMPILE_LANGUAGE:CXX>:${_bbx_omp_cxx_flags}>)
    if(EXISTS "${TORCH_INSTALL_PREFIX}/lib/libgomp.so.1")
      target_link_libraries(_C PRIVATE "${TORCH_INSTALL_PREFIX}/lib/libgomp.so.1")
    else()
      target_link_libraries(_C PRIVATE ${OpenMP_CXX_LIBRARIES})
    endif()
  endif()
  if(BBX_HAS_CUDA)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(_C PRIVATE CUDA::cublas)
  endif()

  set(BBX_TORCH_PREFIX_MAP_FLAGS ${BBX_PREFIX_MAP_FLAGS})
  if(TORCH_INSTALL_PREFIX)
    list(APPEND BBX_TORCH_PREFIX_MAP_FLAGS
      "-ffile-prefix-map=${TORCH_INSTALL_PREFIX}=torch"
      "-fdebug-prefix-map=${TORCH_INSTALL_PREFIX}=torch"
      "-fmacro-prefix-map=${TORCH_INSTALL_PREFIX}=torch"
    )
  endif()
  set(BBX_CUDA_PREFIX_MAP_FLAGS "")
  foreach(_pm IN LISTS BBX_TORCH_PREFIX_MAP_FLAGS)
    list(APPEND BBX_CUDA_PREFIX_MAP_FLAGS "-Xcompiler=${_pm}")
  endforeach()

  if(BBX_DEBUG)
    target_compile_options(_C PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-O0 -g ${BBX_TORCH_PREFIX_MAP_FLAGS}>
      $<$<COMPILE_LANGUAGE:CUDA>:-O0 -g ${BBX_CUDA_PREFIX_MAP_FLAGS}>
    )
  else()
    target_compile_options(_C PRIVATE
      $<$<COMPILE_LANGUAGE:CXX>:-O3 -ffp-contract=off ${BBX_TORCH_PREFIX_MAP_FLAGS}>
      $<$<COMPILE_LANGUAGE:CUDA>:-O3 ${BBX_CUDA_PREFIX_MAP_FLAGS}>
    )
  endif()

  if(UNIX AND NOT APPLE)
    set_target_properties(_C PROPERTIES
      BUILD_RPATH "$ORIGIN/../torch/lib;$ORIGIN/../nvidia/cu13/lib"
      INSTALL_RPATH "$ORIGIN/../torch/lib;$ORIGIN/../nvidia/cu13/lib"
    )
  elseif(APPLE)
    set_target_properties(_C PROPERTIES
      BUILD_RPATH "@loader_path/../torch/lib"
      INSTALL_RPATH "@loader_path/../torch/lib"
    )
  endif()

  install(TARGETS _C LIBRARY DESTINATION pufferlib)
endif()
