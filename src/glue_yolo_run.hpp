#pragma once

#include "yolo_onnx.hpp"

#include <string>
#include <vector>

namespace glue_yolo {

enum class YoloPipelineMode {
  Detection,
  Segmentation,
};

/// Load one class name per line (same format as CLI `--classes`). Skips empty lines; trims ends.
std::vector<std::string> load_class_names_file(const std::string& path);

/// JSON matching CLI `--json` / file output (`schema`: `glue_yolo_onnx/1`).
std::string format_yolo_result_json(const YoloResult& r, const YoloOptions& opt,
                                    const std::string& model_path,
                                    const std::vector<std::string>& class_names,
                                    const std::string* out_image_path = nullptr);

/// Segmentation variant of `format_yolo_result_json`.
std::string format_yolo_seg_result_json(const YoloSegResult& r, const YoloOptions& opt,
                                        const std::string& model_path,
                                        const std::vector<std::string>& class_names,
                                        const std::string* out_image_path = nullptr);

/// @param json_file_path  If non-empty, writes JSON to this file.
/// @param json_to_stdout  If true, prints JSON to stdout (CLI `--json`).
/// @param human_to_stdout If true, prints latency + detections (default CLI). Ignored if `json_to_stdout`.
/// @return 0 on success, 1 on error
int run_pipeline(const std::string& model_path, const std::string& image_path,
                 const std::string& classes_path, const std::string& out_image_path,
                 const std::string& json_file_path, const YoloOptions& opt, bool json_to_stdout,
                 bool human_to_stdout, YoloPipelineMode mode = YoloPipelineMode::Detection);

}  // namespace glue_yolo
