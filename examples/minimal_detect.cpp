// Minimal embedding example: run detection and print JSON (same schema as CLI --json).
// Build with: cmake -B build -S . -DGLUE_YOLO_BUILD_EXAMPLES=ON
// Run: glue_yolo_example_minimal model.onnx image.jpg

#include "glue_yolo_run.hpp"
#include "yolo_onnx.hpp"

#include <iostream>
#include <string>

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: " << argv[0] << " <model.onnx> <image.jpg>\n";
    return 2;
  }
  const std::string model = argv[1];
  const std::string image = argv[2];
  glue_yolo::YoloOptions opt;
  try {
    glue_yolo::YoloResult r = glue_yolo::run_yolo_onnx(model, image, opt, nullptr);
    std::cout << glue_yolo::format_yolo_result_json(r, opt, model, {}, nullptr) << '\n';
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
  return 0;
}
