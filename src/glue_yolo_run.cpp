#include "glue_yolo_run.hpp"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace glue_yolo {
namespace detail {

static std::vector<std::string> load_lines(const std::string& path) {
  std::vector<std::string> lines;
  std::ifstream in(path);
  if (!in)
    return lines;
  std::string line;
  while (std::getline(in, line)) {
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n'))
      line.pop_back();
    size_t a = line.find_first_not_of(" \t");
    if (a == std::string::npos)
      continue;
    size_t b = line.find_last_not_of(" \t");
    lines.push_back(line.substr(a, b - a + 1));
  }
  return lines;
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

static std::string format_json_full(const YoloResult& r, const YoloOptions& opt,
                                    const std::string& model_path,
                                    const std::vector<std::string>& class_names,
                                    const std::string* out_image_path) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(6);
  std::string model_file = model_path;
  try {
    model_file = fs::path(model_path).filename().string();
  } catch (...) {
  }

  os << "{\"ok\":true,"
     << "\"schema\":\"glue_yolo_onnx/1\","
     << "\"latency_ms\":" << r.latency_ms << ","
     << "\"input_size\":" << opt.input_size << ","
     << "\"image\":{\"width\":" << r.orig_width << ",\"height\":" << r.orig_height << "},"
     << "\"model\":\"" << json_escape(model_file) << "\","
     << "\"options\":{"
     << "\"conf_threshold\":" << opt.conf_threshold << ","
     << "\"iou_threshold\":" << opt.iou_threshold << ","
     << "\"max_detections\":" << opt.max_detections << ","
     << "\"ultralytics_export\":" << (opt.ultralytics_export ? "true" : "false")
     << "},"
     << "\"detection_count\":" << r.detections.size() << ",";

  if (out_image_path && !out_image_path->empty()) {
    os << "\"out_image\":\"" << json_escape(*out_image_path) << "\",";
  } else {
    os << "\"out_image\":null,";
  }

  os << "\"detections\":[";

  for (size_t i = 0; i < r.detections.size(); ++i) {
    const auto& d = r.detections[i];
    std::string label = (static_cast<size_t>(d.class_id) < class_names.size())
                            ? class_names[static_cast<size_t>(d.class_id)]
                            : ("class_" + std::to_string(d.class_id));
    if (i)
      os << ',';
    os << '{'
       << "\"class_id\":" << d.class_id << ','
       << "\"label\":\"" << json_escape(label) << "\","
       << "\"confidence\":" << d.confidence << ','
       << "\"box\":{\"x1\":" << d.x1 << ",\"y1\":" << d.y1 << ",\"x2\":" << d.x2 << ",\"y2\":" << d.y2
       << "}"
       << '}';
  }
  os << "]}";
  return os.str();
}

static std::string format_json_seg(const YoloSegResult& r, const YoloOptions& opt,
                                   const std::string& model_path,
                                   const std::vector<std::string>& class_names,
                                   const std::string* out_image_path) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(6);
  std::string model_file = model_path;
  try {
    model_file = fs::path(model_path).filename().string();
  } catch (...) {
  }

  os << "{\"ok\":true,"
     << "\"schema\":\"glue_yolo_onnx/1\","
     << "\"segmentation\":true,"
     << "\"latency_ms\":" << r.latency_ms << ","
     << "\"input_size\":" << opt.input_size << ","
     << "\"image\":{\"width\":" << r.orig_width << ",\"height\":" << r.orig_height << "},"
     << "\"model\":\"" << json_escape(model_file) << "\","
     << "\"options\":{"
     << "\"conf_threshold\":" << opt.conf_threshold << ","
     << "\"iou_threshold\":" << opt.iou_threshold << ","
     << "\"max_detections\":" << opt.max_detections << ","
     << "\"mask_threshold\":" << opt.mask_threshold << ","
     << "\"ultralytics_export\":" << (opt.ultralytics_export ? "true" : "false")
     << "},"
     << "\"mask_grid\":[" << r.mask_grid_h << "," << r.mask_grid_w << "],"
     << "\"detection_count\":" << r.detections.size() << ",";

  if (out_image_path && !out_image_path->empty()) {
    os << "\"out_image\":\"" << json_escape(*out_image_path) << "\",";
  } else {
    os << "\"out_image\":null,";
  }

  os << "\"detections\":[";

  for (size_t i = 0; i < r.detections.size(); ++i) {
    const auto& d = r.detections[i];
    std::string label = (static_cast<size_t>(d.class_id) < class_names.size())
                            ? class_names[static_cast<size_t>(d.class_id)]
                            : ("class_" + std::to_string(d.class_id));
    if (i)
      os << ',';
    os << '{'
       << "\"class_id\":" << d.class_id << ','
       << "\"label\":\"" << json_escape(label) << "\","
       << "\"confidence\":" << d.confidence << ','
       << "\"mask_area_px\":" << d.mask_area_px << ','
       << "\"box\":{\"x1\":" << d.x1 << ",\"y1\":" << d.y1 << ",\"x2\":" << d.x2 << ",\"y2\":" << d.y2
       << "}"
       << '}';
  }
  os << "]}";
  return os.str();
}

static cv::Scalar bgr_color_for_class(int class_id) {
  float hue = std::fmod(static_cast<float>(class_id) * 0.61803398875f, 1.f);
  cv::Mat hsv(1, 1, CV_8UC3);
  hsv.at<cv::Vec3b>(0, 0) =
      cv::Vec3b(static_cast<unsigned char>(hue * 180.f), 220, 255);
  cv::Mat bgr;
  cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
  cv::Vec3b c = bgr.at<cv::Vec3b>(0, 0);
  return cv::Scalar(c[0], c[1], c[2]);
}

static bool write_annotated_image(const std::string& image_path, const YoloResult& r,
                                  const std::vector<std::string>& class_names,
                                  const std::string& out_path) {
  cv::Mat img = cv::imread(image_path, cv::IMREAD_COLOR);
  if (img.empty()) {
    std::cerr << "error: could not re-read image for annotation: " << image_path << "\n";
    return false;
  }

  const int short_side = std::min(img.cols, img.rows);
  const double font_scale = std::max(0.4, std::min(1.2, short_side / 900.0));
  const int box_thick = std::max(1, short_side / 450);
  const int font = cv::FONT_HERSHEY_SIMPLEX;

  for (const auto& d : r.detections) {
    int x1 = static_cast<int>(std::lround(std::max(0.f, d.x1)));
    int y1 = static_cast<int>(std::lround(std::max(0.f, d.y1)));
    int x2 = static_cast<int>(std::lround(std::min(static_cast<float>(img.cols - 1), d.x2)));
    int y2 = static_cast<int>(std::lround(std::min(static_cast<float>(img.rows - 1), d.y2)));
    cv::Scalar col = bgr_color_for_class(d.class_id);
    cv::rectangle(img, cv::Point(x1, y1), cv::Point(x2, y2), col, box_thick);

    std::string lab = (static_cast<size_t>(d.class_id) < class_names.size())
                          ? class_names[static_cast<size_t>(d.class_id)]
                          : ("cls_" + std::to_string(d.class_id));
    char confbuf[48];
    std::snprintf(confbuf, sizeof(confbuf), " %.0f%%", static_cast<double>(d.confidence * 100.f));
    lab += confbuf;

    int baseline = 0;
    cv::Size ts = cv::getTextSize(lab, font, font_scale, 1, &baseline);
    int label_top = y1 - ts.height - 6;
    if (label_top < 0)
      label_top = y2 + 2;
    cv::rectangle(img, cv::Point(x1, label_top),
                  cv::Point(x1 + ts.width + 6, label_top + ts.height + 6), col, -1);
    cv::putText(img, lab, cv::Point(x1 + 3, label_top + ts.height + 2), font, font_scale,
                cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
  }

  if (!cv::imwrite(out_path, img)) {
    std::cerr << "error: failed to write annotated image: " << out_path << "\n";
    return false;
  }
  return true;
}

static bool write_seg_annotated_image(const std::string& image_path, const YoloSegResult& r,
                                      const std::vector<std::string>& class_names,
                                      const std::string& out_path) {
  cv::Mat img = cv::imread(image_path, cv::IMREAD_COLOR);
  if (img.empty()) {
    std::cerr << "error: could not re-read image for annotation: " << image_path << "\n";
    return false;
  }

  const int short_side = std::min(img.cols, img.rows);
  const double font_scale = std::max(0.4, std::min(1.2, short_side / 900.0));
  const int box_thick = std::max(1, short_side / 450);
  const int font = cv::FONT_HERSHEY_SIMPLEX;
  const float alpha = 0.35f;

  for (size_t i = 0; i < r.detections.size(); ++i) {
    const auto& d = r.detections[i];
    cv::Scalar col = bgr_color_for_class(d.class_id);
    if (i < r.instance_masks_u8.size() && !r.instance_masks_u8[i].empty() &&
        r.instance_masks_u8[i].rows == img.rows && r.instance_masks_u8[i].cols == img.cols) {
      const cv::Mat& m = r.instance_masks_u8[i];
      for (int y = 0; y < img.rows; ++y) {
        const uint8_t* mr = m.ptr<uint8_t>(y);
        cv::Vec3b* pr = img.ptr<cv::Vec3b>(y);
        for (int x = 0; x < img.cols; ++x) {
          if (mr[x] < 128)
            continue;
          cv::Vec3b& px = pr[x];
          px[0] = static_cast<unsigned char>(px[0] * (1.f - alpha) + col[0] * alpha);
          px[1] = static_cast<unsigned char>(px[1] * (1.f - alpha) + col[1] * alpha);
          px[2] = static_cast<unsigned char>(px[2] * (1.f - alpha) + col[2] * alpha);
        }
      }
    }

    int x1 = static_cast<int>(std::lround(std::max(0.f, d.x1)));
    int y1 = static_cast<int>(std::lround(std::max(0.f, d.y1)));
    int x2 = static_cast<int>(std::lround(std::min(static_cast<float>(img.cols - 1), d.x2)));
    int y2 = static_cast<int>(std::lround(std::min(static_cast<float>(img.rows - 1), d.y2)));
    cv::rectangle(img, cv::Point(x1, y1), cv::Point(x2, y2), col, box_thick);

    std::string lab = (static_cast<size_t>(d.class_id) < class_names.size())
                          ? class_names[static_cast<size_t>(d.class_id)]
                          : ("cls_" + std::to_string(d.class_id));
    char confbuf[64];
    std::snprintf(confbuf, sizeof(confbuf), " %.0f%% mask_px=%d",
                  static_cast<double>(d.confidence * 100.f), d.mask_area_px);
    lab += confbuf;

    int baseline = 0;
    cv::Size ts = cv::getTextSize(lab, font, font_scale, 1, &baseline);
    int label_top = y1 - ts.height - 6;
    if (label_top < 0)
      label_top = y2 + 2;
    cv::rectangle(img, cv::Point(x1, label_top),
                  cv::Point(x1 + ts.width + 6, label_top + ts.height + 6), col, -1);
    cv::putText(img, lab, cv::Point(x1 + 3, label_top + ts.height + 2), font, font_scale,
                cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
  }

  if (!cv::imwrite(out_path, img)) {
    std::cerr << "error: failed to write annotated image: " << out_path << "\n";
    return false;
  }
  return true;
}

}  // namespace detail

std::vector<std::string> load_class_names_file(const std::string& path) {
  return detail::load_lines(path);
}

std::string format_yolo_result_json(const YoloResult& r, const YoloOptions& opt,
                                    const std::string& model_path,
                                    const std::vector<std::string>& class_names,
                                    const std::string* out_image_path) {
  return detail::format_json_full(r, opt, model_path, class_names, out_image_path);
}

std::string format_yolo_seg_result_json(const YoloSegResult& r, const YoloOptions& opt,
                                        const std::string& model_path,
                                        const std::vector<std::string>& class_names,
                                        const std::string* out_image_path) {
  return detail::format_json_seg(r, opt, model_path, class_names, out_image_path);
}

int run_pipeline(const std::string& model_path, const std::string& image_path,
                 const std::string& classes_path, const std::string& out_image_path,
                 const std::string& json_file_path, const YoloOptions& opt, bool json_to_stdout,
                 bool human_to_stdout, YoloPipelineMode mode) {
  std::vector<std::string> class_names;
  if (!classes_path.empty())
    class_names = detail::load_lines(classes_path);

  const std::vector<std::string>* names_ptr = class_names.empty() ? nullptr : &class_names;

  if (mode == YoloPipelineMode::Segmentation) {
    YoloSegResult r = run_yolo_seg_onnx(model_path, image_path, opt, names_ptr);
    const std::string* op_ptr = out_image_path.empty() ? nullptr : &out_image_path;

    if (!out_image_path.empty()) {
      if (!detail::write_seg_annotated_image(image_path, r, class_names, out_image_path))
        return 1;
      if (human_to_stdout && !json_to_stdout) {
        std::cerr << "wrote: " << out_image_path << "\n";
      }
    }

    const std::string json_str = detail::format_json_seg(r, opt, model_path, class_names, op_ptr);

    if (!json_file_path.empty()) {
      std::ofstream jf(json_file_path, std::ios::binary);
      if (!jf) {
        std::cerr << "error: could not write JSON file: " << json_file_path << "\n";
        return 1;
      }
      jf << json_str << '\n';
    }

    if (json_to_stdout) {
      std::cout << json_str << '\n';
    } else if (human_to_stdout) {
      std::cout << "latency_ms: " << r.latency_ms << "\n";
      std::cout << "count: " << r.detections.size() << "\n";
      std::cout << "mask_grid: " << r.mask_grid_h << "x" << r.mask_grid_w << "\n";
      for (const auto& d : r.detections) {
        std::string label =
            names_ptr && d.class_id >= 0 && d.class_id < static_cast<int>(class_names.size())
                ? class_names[static_cast<size_t>(d.class_id)]
                : ("class_" + std::to_string(d.class_id));
        std::cout << label << " id=" << d.class_id << " conf=" << d.confidence
                  << " mask_area_px=" << d.mask_area_px << " box=" << (int)d.x1 << "," << (int)d.y1
                  << "," << (int)d.x2 << "," << (int)d.y2 << "\n";
      }
    }
    return 0;
  }

  YoloResult r = run_yolo_onnx(model_path, image_path, opt, names_ptr);

  const std::string* op_ptr = out_image_path.empty() ? nullptr : &out_image_path;

  if (!out_image_path.empty()) {
    if (!detail::write_annotated_image(image_path, r, class_names, out_image_path))
      return 1;
    if (human_to_stdout && !json_to_stdout) {
      std::cerr << "wrote: " << out_image_path << "\n";
    }
  }

  const std::string json_str = detail::format_json_full(r, opt, model_path, class_names, op_ptr);

  if (!json_file_path.empty()) {
    std::ofstream jf(json_file_path, std::ios::binary);
    if (!jf) {
      std::cerr << "error: could not write JSON file: " << json_file_path << "\n";
      return 1;
    }
    jf << json_str << '\n';
  }

  if (json_to_stdout) {
    std::cout << json_str << '\n';
  } else if (human_to_stdout) {
    std::cout << "latency_ms: " << r.latency_ms << "\n";
    std::cout << "count: " << r.detections.size() << "\n";
    for (const auto& d : r.detections) {
      std::string label =
          names_ptr && d.class_id >= 0 && d.class_id < static_cast<int>(class_names.size())
              ? class_names[static_cast<size_t>(d.class_id)]
              : ("class_" + std::to_string(d.class_id));
      std::cout << label << " id=" << d.class_id << " conf=" << d.confidence << " box="
                << (int)d.x1 << "," << (int)d.y1 << "," << (int)d.x2 << "," << (int)d.y2 << "\n";
    }
  }
  return 0;
}

}  // namespace glue_yolo
