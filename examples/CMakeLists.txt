add_executable(glue_yolo_example_minimal minimal_detect.cpp)
target_link_libraries(glue_yolo_example_minimal PRIVATE glue_yolo_onnx)

# Same runtime layout as yolo_onnx_cli (Windows shared DLLs next to the exe).
if(WIN32)
  if(EXISTS "${ONNXRUNTIME_ROOT}/lib/onnxruntime.dll")
    add_custom_command(TARGET glue_yolo_example_minimal POST_BUILD
      COMMAND ${CMAKE_COMMAND} -E copy_if_different
        "${ONNXRUNTIME_ROOT}/lib/onnxruntime.dll"
        "$<TARGET_FILE_DIR:glue_yolo_example_minimal>/onnxruntime.dll"
      COMMENT "Copy onnxruntime.dll next to glue_yolo_example_minimal.exe")
  endif()
  foreach(_ocv_tgt IN ITEMS opencv_core opencv_imgproc opencv_imgcodecs)
    if(TARGET ${_ocv_tgt})
      get_target_property(_ocv_dll ${_ocv_tgt} IMPORTED_LOCATION_RELEASE)
      if(NOT _ocv_dll)
        get_target_property(_ocv_dll ${_ocv_tgt} IMPORTED_LOCATION_RELWITHDEBINFO)
      endif()
      if(_ocv_dll AND EXISTS "${_ocv_dll}")
        get_filename_component(_ocv_name "${_ocv_dll}" NAME)
        add_custom_command(TARGET glue_yolo_example_minimal POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "${_ocv_dll}"
            "$<TARGET_FILE_DIR:glue_yolo_example_minimal>/${_ocv_name}"
          COMMENT "Copy ${_ocv_name} next to glue_yolo_example_minimal.exe")
      endif()
    endif()
  endforeach()
endif()
