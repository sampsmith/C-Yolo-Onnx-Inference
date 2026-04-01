#pragma once

#include <opencv2/core.hpp>

#include <cstdint>
#include <string>
#include <vector>

namespace glue_yolo {

struct Detection {
  float x1 = 0, y1 = 0, x2 = 0, y2 = 0;
  int class_id = 0;
  float confidence = 0.f;
};

struct SegDetection {
  float x1 = 0, y1 = 0, x2 = 0, y2 = 0;
  int class_id = 0;
  float confidence = 0.f;
  int mask_area_px = 0;
};

struct YoloOptions {
  int input_size = 640;
  float conf_threshold = 0.25f;
  float iou_threshold = 0.45f;
  int max_detections = 300;
  bool ultralytics_export = true;
  /// Used by YOLO-seg only (instance mask binarization after resize).
  float mask_threshold = 0.5f;
};

struct YoloResult {
  std::vector<Detection> detections;
  double latency_ms = 0;
  int orig_width = 0;
  int orig_height = 0;
};

/// Per-instance full-resolution binary masks (0 / 255), aligned with `detections`.
struct YoloSegResult {
  std::vector<SegDetection> detections;
  std::vector<cv::Mat> instance_masks_u8;
  double latency_ms = 0;
  int orig_width = 0;
  int orig_height = 0;
  int mask_grid_h = 0;
  int mask_grid_w = 0;
};

/// Matches `glue.stages.yolo_onnx.YoloOnnxStage` post-processing (Ultralytics YOLOv8 / YOLO11
/// detection ONNX export `yolo export format=onnx` — not YOLO-seg multi-tensor heads).
YoloResult run_yolo_onnx(
    const std::string& model_path,
    const std::string& image_path,
    const YoloOptions& opt,
    const std::vector<std::string>* class_names);

/// Matches `glue.stages.yolo_seg_onnx.YoloSegOnnxStage`: rank-3 predictions + rank-4 mask protos.
/// @throws std::runtime_error if the ONNX is not a YOLO-seg export (no rank-4 prototype output).
YoloSegResult run_yolo_seg_onnx(
    const std::string& model_path,
    const std::string& image_path,
    const YoloOptions& opt,
    const std::vector<std::string>* class_names);

}  // namespace glue_yolo
