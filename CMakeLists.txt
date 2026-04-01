cmake_minimum_required(VERSION 3.16)
project(glue_yolo_onnx VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(GLUE_YOLO_BUILD_CLI "Build the yolo_onnx_cli tool" ON)
option(GLUE_YOLO_BUILD_EXAMPLES "Build example programs (see examples/)" OFF)
option(GLUE_YOLO_COPY_RUNTIME_DLLS
  "Copy onnxruntime and OpenCV DLLs next to yolo_onnx_cli.exe (turn OFF if you static-link everything)"
  ON)

# Local third-party trees under cpp_yolo_onnx/LIBS/ (optional; override with -D or env)
set(_LIBS "${CMAKE_CURRENT_SOURCE_DIR}/LIBS")

if(OpenCV_DIR AND NOT EXISTS "${OpenCV_DIR}/OpenCVConfig.cmake")
  message(STATUS "Ignoring invalid OpenCV_DIR: ${OpenCV_DIR}")
  unset(OpenCV_DIR CACHE)
endif()
if(NOT OpenCV_DIR AND DEFINED ENV{OpenCV_DIR})
  set(OpenCV_DIR "$ENV{OpenCV_DIR}")
  string(STRIP "${OpenCV_DIR}" OpenCV_DIR)
  string(REGEX REPLACE "^\"(.*)\"$" "\\1" OpenCV_DIR "${OpenCV_DIR}")
endif()
if(OpenCV_DIR AND NOT EXISTS "${OpenCV_DIR}/OpenCVConfig.cmake")
  unset(OpenCV_DIR CACHE)
  set(OpenCV_DIR "")
endif()

if(NOT OpenCV_DIR)
  set(_ocv_candidates
    "${_LIBS}/opencv/install/x64/vc17/lib"
    "${_LIBS}/opencv/install/x64/vc16/lib"
    "${_LIBS}/opencv/build/x64/vc16/lib"
    "${_LIBS}/opencv/build/x64/vc17/lib"
    "${_LIBS}/opencv/sources/build-x64/win-install/x64/vc17/lib"
    "${_LIBS}/opencv/sources/build-x64/win-install/x64/vc16/lib"
    "${_LIBS}/opencv/install"
  )
  foreach(_c IN LISTS _ocv_candidates)
    if(EXISTS "${_c}/OpenCVConfig.cmake")
      set(OpenCV_DIR "${_c}")
      break()
    endif()
  endforeach()
endif()

if(NOT DEFINED ONNXRUNTIME_ROOT AND DEFINED ENV{ONNXRUNTIME_ROOT})
  set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}")
endif()
if(ONNXRUNTIME_ROOT)
  string(STRIP "${ONNXRUNTIME_ROOT}" ONNXRUNTIME_ROOT)
  string(REGEX REPLACE "^\"(.*)\"$" "\\1" ONNXRUNTIME_ROOT "${ONNXRUNTIME_ROOT}")
endif()
if(ONNXRUNTIME_ROOT AND NOT EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
  message(STATUS "Ignoring invalid ONNXRUNTIME_ROOT: ${ONNXRUNTIME_ROOT}")
  unset(ONNXRUNTIME_ROOT CACHE)
  set(ONNXRUNTIME_ROOT "")
endif()
if(NOT ONNXRUNTIME_ROOT)
  file(GLOB _ort_candidates LIST_DIRECTORIES true "${_LIBS}/onnxruntime-*")
  foreach(_d IN LISTS _ort_candidates)
    if(NOT EXISTS "${_d}/include/onnxruntime_cxx_api.h")
      continue()
    endif()
    if(WIN32 AND EXISTS "${_d}/lib/onnxruntime.lib")
      set(ONNXRUNTIME_ROOT "${_d}")
      break()
    elseif(APPLE AND EXISTS "${_d}/lib/libonnxruntime.dylib")
      set(ONNXRUNTIME_ROOT "${_d}")
      break()
    elseif(UNIX AND NOT APPLE AND EXISTS "${_d}/lib/libonnxruntime.so")
      set(ONNXRUNTIME_ROOT "${_d}")
      break()
    endif()
  endforeach()
endif()

find_package(OpenCV QUIET COMPONENTS core imgproc imgcodecs)
if(NOT OpenCV_FOUND)
  message(FATAL_ERROR
    "OpenCV not found (find_package failed).\n"
    "  • Set OpenCV_DIR to the directory that contains OpenCVConfig.cmake, e.g.:\n"
    "      cmake -B build -S . -DOpenCV_DIR=C:/path/to/opencv/build/x64/vc17/lib\n"
    "  • Or set env OpenCV_DIR to that path before running cmake.\n"
    "  • If you use the bundled cpp_yolo_onnx/LIBS/opencv tree, ensure it is present.\n"
    "  • Clear a bad cached path: delete build/CMakeCache.txt or: cmake -U OpenCV_DIR -B build\n")
endif()
message(STATUS "OpenCV_DIR=${OpenCV_DIR}  version=${OpenCV_VERSION}")

if(NOT ONNXRUNTIME_ROOT)
  message(FATAL_ERROR
    "Set ONNXRUNTIME_ROOT to your ONNX Runtime install root (folders include/ and lib/), "
    "or place an extracted onnxruntime-* zip under cpp_yolo_onnx/LIBS/. "
    "Example: cmake -DONNXRUNTIME_ROOT=C:/onnxruntime-win-x64-1.22.0 ..")
endif()

add_library(glue_yolo_onnx STATIC
  src/yolo_onnx.cpp
  src/glue_yolo_run.cpp
)
add_library(glue_yolo_onnx::glue_yolo_onnx ALIAS glue_yolo_onnx)

target_include_directories(glue_yolo_onnx PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
  $<INSTALL_INTERFACE:include/glue_yolo>
)

# PRIVATE: ONNX headers only needed to compile this target. PUBLIC link dirs: consumers must resolve onnxruntime when linking the static lib.
target_include_directories(glue_yolo_onnx PRIVATE "${ONNXRUNTIME_ROOT}/include")
target_link_directories(glue_yolo_onnx PUBLIC "${ONNXRUNTIME_ROOT}/lib")

if(WIN32)
  target_link_libraries(glue_yolo_onnx PUBLIC onnxruntime ${OpenCV_LIBS})
else()
  target_link_libraries(glue_yolo_onnx PUBLIC onnxruntime ${OpenCV_LIBS})
endif()

if(MSVC)
  target_compile_definitions(glue_yolo_onnx PRIVATE _CRT_SECURE_NO_WARNINGS)
endif()

if(GLUE_YOLO_BUILD_CLI)
  add_executable(yolo_onnx_cli src/main.cpp)
  if(WIN32)
    target_sources(yolo_onnx_cli PRIVATE src/win_unified_gui.cpp src/win_gui_helpers.cpp)
  endif()
  target_link_libraries(yolo_onnx_cli PRIVATE glue_yolo_onnx)
  if(WIN32)
    target_link_libraries(yolo_onnx_cli PRIVATE ole32 comdlg32 shell32 user32)
    if(GLUE_YOLO_COPY_RUNTIME_DLLS)
      if(EXISTS "${ONNXRUNTIME_ROOT}/lib/onnxruntime.dll")
        add_custom_command(TARGET yolo_onnx_cli POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${ONNXRUNTIME_ROOT}/lib/onnxruntime.dll"
            "$<TARGET_FILE_DIR:yolo_onnx_cli>/onnxruntime.dll"
          COMMENT "Copy onnxruntime.dll next to yolo_onnx_cli.exe")
      endif()
      foreach(_ocv_tgt IN ITEMS opencv_core opencv_imgproc opencv_imgcodecs)
        if(TARGET ${_ocv_tgt})
          get_target_property(_ocv_dll ${_ocv_tgt} IMPORTED_LOCATION_RELEASE)
          if(NOT _ocv_dll)
            get_target_property(_ocv_dll ${_ocv_tgt} IMPORTED_LOCATION_RELWITHDEBINFO)
          endif()
          if(_ocv_dll AND EXISTS "${_ocv_dll}")
            get_filename_component(_ocv_name "${_ocv_dll}" NAME)
            add_custom_command(TARGET yolo_onnx_cli POST_BUILD
              COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${_ocv_dll}"
                "$<TARGET_FILE_DIR:yolo_onnx_cli>/${_ocv_name}"
              COMMENT "Copy ${_ocv_name} next to yolo_onnx_cli.exe")
          endif()
        endif()
      endforeach()
    endif()
  else()
    if(EXISTS "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so")
      add_custom_command(TARGET yolo_onnx_cli POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so"
          "$<TARGET_FILE_DIR:yolo_onnx_cli>/libonnxruntime.so"
        COMMENT "Copy libonnxruntime.so next to yolo_onnx_cli")
    elseif(EXISTS "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.dylib")
      add_custom_command(TARGET yolo_onnx_cli POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
          "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.dylib"
          "$<TARGET_FILE_DIR:yolo_onnx_cli>/libonnxruntime.dylib"
        COMMENT "Copy libonnxruntime.dylib next to yolo_onnx_cli")
    endif()
  endif()
  if(MSVC)
    target_compile_definitions(yolo_onnx_cli PRIVATE _CRT_SECURE_NO_WARNINGS)
  endif()
endif()

if(GLUE_YOLO_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()
