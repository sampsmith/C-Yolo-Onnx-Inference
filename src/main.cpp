#include "glue_yolo_run.hpp"
#include "yolo_onnx.hpp"

#include <cstdio>
#include <cstdlib>

#ifdef _WIN32
#include "win_interactive.hpp"
#endif

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

namespace fs = std::filesystem;

static void print_usage(const char* argv0) {
  std::cerr
      << "Usage: " << argv0 << " --model <file.onnx> --image <file.jpg|png> [options]\n"
      << "Models: Ultralytics YOLOv8 / YOLO11 ONNX — detection (`yolo export model=yolo11n.pt format=onnx`)\n"
      << "        or segmentation (`yolo export model=yolo11n-seg.pt format=onnx`).\n"
#ifdef _WIN32
      << "  --interactive, -i     Same full GUI as running with no arguments.\n"
#endif
      << "Options (defaults match glue YoloOnnxStage / YoloSegOnnxStage):\n"
      << "  --mode <detection|segmentation>   Inference path (default detection).\n"
      << "  --input-size <int>     Letterbox size (default 640)\n"
      << "  --conf <float>         Confidence threshold (default 0.25)\n"
      << "  --iou <float>          IoU threshold for NMS (default 0.45)\n"
      << "  --max-det <int>        Max detections after NMS (default 300)\n"
      << "  --mask-threshold <float>  Segmentation only: binarize masks (default 0.5)\n"
      << "  --classes <file.txt>   One class name per line (optional)\n"
      << "  --legacy               Legacy export: center xywh + raw logits (not Ultralytics)\n"
      << "  --json                 Print one JSON object to stdout (for tools / scripts)\n"
      << "  --json-out <path>      Also write JSON to this file (can combine with --json)\n"
      << "  --out-image <path>     Save a copy of the image with boxes/labels drawn\n"
      << "  -h, --help             Show this help\n"
      << "\n"
      << "Example:\n"
      << "  " << fs::path(argv0).filename().string()
      << " --model yolo11n.onnx --image in.jpg --classes coco80.txt --json --out-image out.jpg\n";
}

static std::string json_escape(const std::string& s) {
  std::string o;
  o.reserve(s.size() + 8);
  for (char ch : s) {
    unsigned char c = static_cast<unsigned char>(ch);
    switch (c) {
      case '"':
        o += "\\\"";
        break;
      case '\\':
        o += "\\\\";
        break;
      case '\n':
        o += "\\n";
        break;
      case '\r':
        o += "\\r";
        break;
      case '\t':
        o += "\\t";
        break;
      default:
        if (c < 0x20) {
          char buf[16];
          std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
          o += buf;
        } else {
          o += static_cast<char>(c);
        }
    }
  }
  return o;
}

int main(int argc, char** argv) {
#ifdef _WIN32
  if (argc == 1) {
    return run_windows_interactive_mode(argv[0]);
  }
#endif

  std::string model_path, image_path, classes_path, out_image_path, json_file_path;
  glue_yolo::YoloOptions opt;
  bool json_out = false;
  bool interactive = false;
  glue_yolo::YoloPipelineMode pipeline_mode = glue_yolo::YoloPipelineMode::Detection;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-h" || a == "--help") {
      print_usage(argv[0]);
      return 0;
    }
    auto need = [&](const char* name) -> const char* {
      if (i + 1 >= argc) {
        std::cerr << "missing value after " << name << "\n";
        std::exit(2);
      }
      return argv[++i];
    };
#ifdef _WIN32
    if (a == "--interactive" || a == "-i") {
      interactive = true;
      continue;
    }
#endif
    if (a == "--model")
      model_path = need("--model");
    else if (a == "--image")
      image_path = need("--image");
    else if (a == "--input-size")
      opt.input_size = std::stoi(need("--input-size"));
    else if (a == "--conf")
      opt.conf_threshold = std::stof(need("--conf"));
    else if (a == "--iou")
      opt.iou_threshold = std::stof(need("--iou"));
    else if (a == "--max-det")
      opt.max_detections = std::stoi(need("--max-det"));
    else if (a == "--classes")
      classes_path = need("--classes");
    else if (a == "--mode") {
      std::string m = need("--mode");
      if (m == "detection" || m == "detect")
        pipeline_mode = glue_yolo::YoloPipelineMode::Detection;
      else if (m == "segmentation" || m == "seg")
        pipeline_mode = glue_yolo::YoloPipelineMode::Segmentation;
      else {
        std::cerr << "invalid --mode (use detection or segmentation)\n";
        print_usage(argv[0]);
        return 2;
      }
    } else if (a == "--mask-threshold")
      opt.mask_threshold = std::stof(need("--mask-threshold"));
    else if (a == "--legacy")
      opt.ultralytics_export = false;
    else if (a == "--json")
      json_out = true;
    else if (a == "--out-image")
      out_image_path = need("--out-image");
    else if (a == "--json-out")
      json_file_path = need("--json-out");
    else {
      std::cerr << "unknown argument: " << a << "\n";
      print_usage(argv[0]);
      return 2;
    }
  }

#ifdef _WIN32
  if (interactive) {
    return run_windows_interactive_mode(argv[0]);
  }
#endif

  if (model_path.empty() || image_path.empty()) {
    print_usage(argv[0]);
    return 2;
  }

  try {
    const bool json_to_stdout = json_out;
    const bool human_to_stdout = !json_out;
    return glue_yolo::run_pipeline(model_path, image_path, classes_path, out_image_path, json_file_path,
                                   opt, json_to_stdout, human_to_stdout, pipeline_mode);
  } catch (const std::exception& e) {
    if (json_out) {
      std::string msg = json_escape(e.what());
      std::cout << "{\"ok\":false,\"error\":\"" << msg << "\"}\n";
    } else {
      std::cerr << "error: " << e.what() << "\n";
    }
    return 1;
  }
}
