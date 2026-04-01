#include "yolo_onnx.hpp"

#include <onnxruntime_cxx_api.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <stdexcept>

namespace glue_yolo {
namespace {

static float sigmoid(float x) {
  if (x >= 0.f)
    return 1.f / (1.f + std::exp(-x));
  const float z = std::exp(x);
  return z / (1.f + z);
}

static void class_scores_to_probs(const float* raw, int nc, float* out_prob) {
  float mn = raw[0], mx = raw[0];
  for (int i = 1; i < nc; ++i) {
    mn = std::min(mn, raw[i]);
    mx = std::max(mx, raw[i]);
  }
  if (mn >= -0.05f && mx <= 1.01f) {
    for (int i = 0; i < nc; ++i)
      out_prob[i] = std::clamp(raw[i], 0.f, 1.f);
  } else {
    for (int i = 0; i < nc; ++i)
      out_prob[i] = sigmoid(raw[i]);
  }
}

static cv::Mat letterbox_bgr(const cv::Mat& image_bgr, int new_size, float& pad_w, float& pad_h,
                             float& ratio, int* out_nh = nullptr, int* out_nw = nullptr) {
  int h = image_bgr.rows, w = image_bgr.cols;
  ratio = std::min(static_cast<float>(new_size) / h, static_cast<float>(new_size) / w);
  int nw = static_cast<int>(std::lround(w * ratio));
  int nh = static_cast<int>(std::lround(h * ratio));
  cv::Mat resized;
  cv::resize(image_bgr, resized, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
  nh = resized.rows;
  nw = resized.cols;
  if (out_nh)
    *out_nh = nh;
  if (out_nw)
    *out_nw = nw;
  int dw = new_size - nw, dh = new_size - nh;
  pad_w = dw / 2.f;
  pad_h = dh / 2.f;
  cv::Mat out(new_size, new_size, CV_8UC3, cv::Scalar(114, 114, 114));
  resized.copyTo(out(cv::Rect(static_cast<int>(pad_w), static_cast<int>(pad_h), nw, nh)));
  return out;
}

static void bgr_to_nchw01(const cv::Mat& lb, std::vector<float>& blob) {
  int h = lb.rows, w = lb.cols;
  blob.resize(3 * h * w);
  for (int y = 0; y < h; ++y) {
    const uint8_t* row = lb.ptr<uint8_t>(y);
    for (int x = 0; x < w; ++x) {
      const uint8_t b = row[x * 3 + 0], g = row[x * 3 + 1], r = row[x * 3 + 2];
      blob[0 * h * w + y * w + x] = r / 255.f;
      blob[1 * h * w + y * w + x] = g / 255.f;
      blob[2 * h * w + y * w + x] = b / 255.f;
    }
  }
}

static int valid_count_xyxy(const float* xy, int nrows, float im) {
  int cnt = 0;
  for (int i = 0; i < nrows; ++i) {
    float w = xy[i * 4 + 2] - xy[i * 4 + 0];
    float h = xy[i * 4 + 3] - xy[i * 4 + 1];
    if (w > 1.f && h > 1.f && w <= im && h <= im)
      ++cnt;
  }
  return cnt;
}

static void xywh_to_xyxy_row(const float* box, float* out) {
  float x = box[0], y = box[1], w = box[2], h = box[3];
  out[0] = x - w / 2.f;
  out[1] = y - h / 2.f;
  out[2] = x + w / 2.f;
  out[3] = y + h / 2.f;
}

static void letterbox_xyxy_to_xyxy_ultra(const float* box, float im, float* out_direct,
                                         float* out_from_cxywh) {
  for (int k = 0; k < 4; ++k)
    out_direct[k] = box[k];
  out_direct[0] = std::clamp(out_direct[0], 0.f, im);
  out_direct[2] = std::clamp(out_direct[2], 0.f, im);
  out_direct[1] = std::clamp(out_direct[1], 0.f, im);
  out_direct[3] = std::clamp(out_direct[3], 0.f, im);

  xywh_to_xyxy_row(box, out_from_cxywh);
  out_from_cxywh[0] = std::clamp(out_from_cxywh[0], 0.f, im);
  out_from_cxywh[2] = std::clamp(out_from_cxywh[2], 0.f, im);
  out_from_cxywh[1] = std::clamp(out_from_cxywh[1], 0.f, im);
  out_from_cxywh[3] = std::clamp(out_from_cxywh[3], 0.f, im);
}

/// Same choice as Python `_letterbox_xyxy_to_xyxy_ultra` for the whole (N,4) box tensor.
static void ultra_xyxy_batch(const float* box_nc4, int n, float im, std::vector<float>& xyxy_out) {
  std::vector<float> direct(static_cast<size_t>(n) * 4), from_c(static_cast<size_t>(n) * 4);
  for (int i = 0; i < n; ++i) {
    letterbox_xyxy_to_xyxy_ultra(box_nc4 + i * 4, im, direct.data() + i * 4, from_c.data() + i * 4);
  }
  int vd = valid_count_xyxy(direct.data(), n, im);
  int vc = valid_count_xyxy(from_c.data(), n, im);
  const float* src = vd >= vc ? direct.data() : from_c.data();
  xyxy_out.assign(src, src + n * 4);
}

static void scale_boxes_to_original(std::vector<float>& xyxy, int n, float pad_w, float pad_h,
                                    float ratio, int orig_w, int orig_h) {
  for (int i = 0; i < n; ++i) {
    float& x1 = xyxy[i * 4 + 0], &y1 = xyxy[i * 4 + 1], &x2 = xyxy[i * 4 + 2], &y2 = xyxy[i * 4 + 3];
    x1 -= pad_w;
    x2 -= pad_w;
    y1 -= pad_h;
    y2 -= pad_h;
    x1 /= ratio;
    x2 /= ratio;
    y1 /= ratio;
    y2 /= ratio;
    x1 = std::clamp(x1, 0.f, static_cast<float>(orig_w));
    x2 = std::clamp(x2, 0.f, static_cast<float>(orig_w));
    y1 = std::clamp(y1, 0.f, static_cast<float>(orig_h));
    y2 = std::clamp(y2, 0.f, static_cast<float>(orig_h));
  }
}

static bool looks_like_end2end_nms_rows(const float* pred, int rows, int cols) {
  if (cols != 6 || rows > 4096 || rows < 1)
    return false;
  float max_cls = 0.f;
  for (int i = 0; i < rows; ++i) {
    float c = pred[i * 6 + 5];
    float d = std::abs(c - std::round(c));
    if (d >= 1e-3f)
      return false;
    max_cls = std::max(max_cls, std::abs(std::round(c)));
  }
  return max_cls <= 2000.f;
}

static void transpose_2d(const float* a, int r, int c, std::vector<float>& out) {
  out.resize(static_cast<size_t>(r) * c);
  for (int i = 0; i < r; ++i)
    for (int j = 0; j < c; ++j)
      out[static_cast<size_t>(j) * r + i] = a[i * c + j];
}

static void flatten_predictions(const float* data, const std::vector<int64_t>& shape,
                                std::vector<float>& out, int& rows, int& cols) {
  if (shape.size() == 3) {
    int64_t a = shape[1], c = shape[2];
    const float* p = data;
    std::vector<float> twod;
    twod.assign(p, p + a * c);
    if (a < c) {
      transpose_2d(twod.data(), static_cast<int>(a), static_cast<int>(c), out);
      rows = static_cast<int>(c);
      cols = static_cast<int>(a);
    } else {
      out = std::move(twod);
      rows = static_cast<int>(a);
      cols = static_cast<int>(c);
    }
    return;
  }
  if (shape.size() == 2) {
    int r = static_cast<int>(shape[0]), c = static_cast<int>(shape[1]);
    if (r < c) {
      transpose_2d(data, r, c, out);
      rows = c;
      cols = r;
    } else {
      rows = r;
      cols = c;
      out.assign(data, data + rows * cols);
    }
    return;
  }
  if (shape.size() >= 1) {
    int64_t last = shape.back();
    int64_t prod = 1;
    for (size_t i = 0; i + 1 < shape.size(); ++i) {
      if (shape[i] < 0)
        throw std::runtime_error("dynamic dimension in YOLO output; unsupported in this sample");
      prod *= shape[i];
    }
    rows = static_cast<int>(prod);
    cols = static_cast<int>(last);
    out.assign(data, data + static_cast<size_t>(rows) * cols);
    return;
  }
  throw std::runtime_error("empty YOLO output shape");
}

static int select_detection_output(const std::vector<std::vector<float>>& flat_outputs,
                                   const std::vector<std::pair<int, int>>& dims_list) {
  for (size_t oi = 0; oi < flat_outputs.size(); ++oi) {
    const auto& f = flat_outputs[oi];
    int r = dims_list[oi].first, c = dims_list[oi].second;
    if (c == 6 && r <= 4096 && r >= 1 && looks_like_end2end_nms_rows(f.data(), r, c))
      return static_cast<int>(oi);
  }
  int best = -1;
  int best_score = -1;
  for (size_t oi = 0; oi < flat_outputs.size(); ++oi) {
    int r = dims_list[oi].first, c = dims_list[oi].second;
    if (c >= 6) {
      int s = r * c;
      if (s > best_score) {
        best_score = s;
        best = static_cast<int>(oi);
      }
    }
  }
  if (best >= 0)
    return best;
  return 0;
}

static std::vector<int> nms_xyxy(const float* boxes, const float* scores, int n, float iou_threshold) {
  if (n <= 0)
    return {};
  std::vector<double> areas(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    float x1 = boxes[i * 4 + 0], y1 = boxes[i * 4 + 1], x2 = boxes[i * 4 + 2], y2 = boxes[i * 4 + 3];
    double w = std::max(0.0, static_cast<double>(x2 - x1));
    double h = std::max(0.0, static_cast<double>(y2 - y1));
    areas[static_cast<size_t>(i)] = w * h;
  }
  std::vector<int> order(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i)
    order[static_cast<size_t>(i)] = i;
  std::sort(order.begin(), order.end(),
            [&](int a, int b) { return scores[a] > scores[b]; });

  std::vector<int> keep;
  std::vector<int> remaining = order;
  while (!remaining.empty()) {
    int i = remaining[0];
    keep.push_back(i);
    if (remaining.size() == 1)
      break;
    float x1i = boxes[i * 4 + 0], y1i = boxes[i * 4 + 1], x2i = boxes[i * 4 + 2], y2i = boxes[i * 4 + 3];
    std::vector<int> next;
    next.reserve(remaining.size() - 1);
    for (size_t k = 1; k < remaining.size(); ++k) {
      int j = remaining[k];
      float x1j = boxes[j * 4 + 0], y1j = boxes[j * 4 + 1], x2j = boxes[j * 4 + 2], y2j = boxes[j * 4 + 3];
      float xx1 = std::max(x1i, x1j), yy1 = std::max(y1i, y1j);
      float xx2 = std::min(x2i, x2j), yy2 = std::min(y2i, y2j);
      float w = std::max(0.f, xx2 - xx1);
      float h = std::max(0.f, yy2 - yy1);
      double inter = static_cast<double>(w) * static_cast<double>(h);
      double union_ = std::max(areas[static_cast<size_t>(i)] + areas[static_cast<size_t>(j)] - inter, 1e-8);
      double iou = inter / union_;
      if (iou < static_cast<double>(iou_threshold))
        next.push_back(j);
    }
    remaining = std::move(next);
  }
  return keep;
}

static void sigmoid_array_inplace(std::vector<float>& v) {
  for (float& x : v) {
    x = std::clamp(x, -500.f, 500.f);
    x = sigmoid(x);
  }
}

static void orig_xyxy_to_letterbox(float* xyxy, int n, float pad_w, float pad_h, float ratio,
                                   float input_size) {
  for (int i = 0; i < n; ++i) {
    float& x1 = xyxy[i * 4 + 0];
    float& y1 = xyxy[i * 4 + 1];
    float& x2 = xyxy[i * 4 + 2];
    float& y2 = xyxy[i * 4 + 3];
    x1 *= ratio;
    x2 *= ratio;
    y1 *= ratio;
    y2 *= ratio;
    x1 += pad_w;
    x2 += pad_w;
    y1 += pad_h;
    y2 += pad_h;
    x1 = std::clamp(x1, 0.f, input_size);
    x2 = std::clamp(x2, 0.f, input_size);
    y1 = std::clamp(y1, 0.f, input_size);
    y2 = std::clamp(y2, 0.f, input_size);
  }
}

static void crop_mask_grid(float* masks_k_hw, int k, int mh, int mw, const float* boxes_xyxy_grid) {
  for (int i = 0; i < k; ++i) {
    float x1 = boxes_xyxy_grid[i * 4 + 0], y1 = boxes_xyxy_grid[i * 4 + 1];
    float x2 = boxes_xyxy_grid[i * 4 + 2], y2 = boxes_xyxy_grid[i * 4 + 3];
    int x1i = static_cast<int>(std::floor(x1));
    int x2i = static_cast<int>(std::ceil(x2));
    int y1i = static_cast<int>(std::floor(y1));
    int y2i = static_cast<int>(std::ceil(y2));
    x1i = std::clamp(x1i, 0, mw);
    x2i = std::clamp(x2i, 0, mw);
    y1i = std::clamp(y1i, 0, mh);
    y2i = std::clamp(y2i, 0, mh);
    float* plane = masks_k_hw + static_cast<size_t>(i) * mh * mw;
    for (int yy = 0; yy < mh; ++yy) {
      for (int xx = 0; xx < mw; ++xx) {
        bool inside = (xx >= x1i) && (xx < x2i) && (yy >= y1i) && (yy < y2i);
        if (!inside)
          plane[yy * mw + xx] = 0.f;
      }
    }
  }
}

static std::vector<cv::Mat> instance_masks_fullres(
    const float* coef_k_nm, int k, int nm, const float* protos_nmhw, int mh, int mw,
    const float* xyxy_orig, int orig_h, int orig_w, float pad_w, float pad_h, float ratio,
    int nh, int nw, int input_size, float mask_threshold) {
  const int hw = mh * mw;
  std::vector<float> logits(static_cast<size_t>(k) * hw);
  for (int i = 0; i < k; ++i) {
    for (int j = 0; j < hw; ++j) {
      float s = 0.f;
      for (int t = 0; t < nm; ++t)
        s += coef_k_nm[i * nm + t] * protos_nmhw[t * hw + j];
      logits[static_cast<size_t>(i) * hw + j] = s;
    }
  }
  sigmoid_array_inplace(logits);
  std::vector<float> masks_k(static_cast<size_t>(k) * mh * mw);
  std::copy(logits.begin(), logits.end(), masks_k.begin());

  const float im = static_cast<float>(input_size);
  std::vector<float> xyxy_lb(static_cast<size_t>(k) * 4);
  std::memcpy(xyxy_lb.data(), xyxy_orig, static_cast<size_t>(k) * 4 * sizeof(float));
  orig_xyxy_to_letterbox(xyxy_lb.data(), k, pad_w, pad_h, ratio, im);

  std::vector<float> boxes_g(static_cast<size_t>(k) * 4);
  for (int i = 0; i < k; ++i) {
    boxes_g[i * 4 + 0] = xyxy_lb[i * 4 + 0] * (static_cast<float>(mw) / im);
    boxes_g[i * 4 + 1] = xyxy_lb[i * 4 + 1] * (static_cast<float>(mh) / im);
    boxes_g[i * 4 + 2] = xyxy_lb[i * 4 + 2] * (static_cast<float>(mw) / im);
    boxes_g[i * 4 + 3] = xyxy_lb[i * 4 + 3] * (static_cast<float>(mh) / im);
  }
  crop_mask_grid(masks_k.data(), k, mh, mw, boxes_g.data());

  const int top_i = static_cast<int>(std::lround(pad_h));
  const int left_i = static_cast<int>(std::lround(pad_w));

  std::vector<cv::Mat> out;
  out.reserve(static_cast<size_t>(k));
  for (int i = 0; i < k; ++i) {
    cv::Mat m(mh, mw, CV_32F, masks_k.data() + static_cast<size_t>(i) * mh * mw);
    cv::Mat up;
    cv::resize(m, up, cv::Size(input_size, input_size), 0, 0, cv::INTER_LINEAR);
    int x = left_i, y = top_i;
    int cw = nw, ch = nh;
    if (x < 0)
      x = 0;
    if (y < 0)
      y = 0;
    if (x + cw > up.cols)
      cw = up.cols - x;
    if (y + ch > up.rows)
      ch = up.rows - y;
    cv::Mat crop;
    if (cw <= 0 || ch <= 0 || x >= up.cols || y >= up.rows) {
      crop = cv::Mat::zeros(orig_h, orig_w, CV_32F);
    } else {
      cv::Mat roi = up(cv::Rect(x, y, cw, ch));
      cv::resize(roi, crop, cv::Size(orig_w, orig_h), 0, 0, cv::INTER_LINEAR);
    }
    cv::Mat u8;
    cv::threshold(crop, u8, mask_threshold, 255.0, cv::THRESH_BINARY);
    u8.convertTo(u8, CV_8UC1);
    out.push_back(u8);
  }
  return out;
}

static int proto_pick_tuple(const std::vector<int64_t>& shp) {
  if (shp.size() != 4)
    return 0;
  int64_t c = shp[1], h = shp[2], w = shp[3];
  int sq = (h == w && h >= 8) ? 1 : 0;
  int ch_ok = (c <= 512) ? 1 : 0;
  return sq * 1000 + ch_ok * 100 + static_cast<int>(std::min(c, static_cast<int64_t>(256)));
}

static int pred_pick_score(const std::vector<int64_t>& shp) {
  if (shp.size() != 3)
    return 0;
  return static_cast<int>(std::max(shp[1], shp[2]));
}

}  // namespace

YoloResult run_yolo_onnx(const std::string& model_path, const std::string& image_path,
                         const YoloOptions& opt, const std::vector<std::string>* class_names) {
  (void)class_names;
  auto t0 = std::chrono::steady_clock::now();

  cv::Mat img = cv::imread(image_path, cv::IMREAD_COLOR);
  if (img.empty())
    throw std::runtime_error("failed to read image: " + image_path);

  int orig_h = img.rows, orig_w = img.cols;
  float pad_w = 0, pad_h = 0, ratio = 1.f;
  cv::Mat lb = letterbox_bgr(img, opt.input_size, pad_w, pad_h, ratio);

  std::vector<float> blob;
  bgr_to_nchw01(lb, blob);

  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "yolo_onnx_cli");
  Ort::SessionOptions session_options;
  session_options.SetIntraOpNumThreads(1);
#ifdef _WIN32
  std::wstring wmodel = std::filesystem::path(model_path).wstring();
  Ort::Session session(env, wmodel.c_str(), session_options);
#else
  Ort::Session session(env, model_path.c_str(), session_options);
#endif

  Ort::AllocatorWithDefaultOptions allocator;
  auto in_name_alloc = session.GetInputNameAllocated(0, allocator);
  const char* input_names[] = {in_name_alloc.get()};

  std::vector<Ort::AllocatedStringPtr> out_name_ptrs;
  std::vector<const char*> output_names;
  size_t n_out = session.GetOutputCount();
  out_name_ptrs.reserve(n_out);
  output_names.reserve(n_out);
  for (size_t i = 0; i < n_out; ++i) {
    out_name_ptrs.push_back(session.GetOutputNameAllocated(i, allocator));
    output_names.push_back(out_name_ptrs.back().get());
  }

  std::vector<int64_t> input_shape = {1, 3, opt.input_size, opt.input_size};
  Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
      mem, blob.data(), blob.size(), input_shape.data(), input_shape.size());

  auto outs = session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names.data(),
                          output_names.size());

  std::vector<std::vector<float>> flat_outputs;
  std::vector<std::pair<int, int>> dims_list;
  flat_outputs.reserve(outs.size());
  dims_list.reserve(outs.size());

  for (auto& ov : outs) {
    auto ti = ov.GetTensorTypeAndShapeInfo();
    std::vector<int64_t> shape = ti.GetShape();
    const float* data = ov.GetTensorData<float>();
    std::vector<float> flat;
    int rows = 0, cols = 0;
    flatten_predictions(data, shape, flat, rows, cols);
    flat_outputs.push_back(std::move(flat));
    dims_list.push_back({rows, cols});
  }

  int sel = select_detection_output(flat_outputs, dims_list);
  const std::vector<float>& pred = flat_outputs[sel];
  int pr = dims_list[sel].first, pc = dims_list[sel].second;

  std::vector<Detection> detections;
  float im = static_cast<float>(opt.input_size);

  if (looks_like_end2end_nms_rows(pred.data(), pr, pc)) {
    std::vector<float> xyxy;
    std::vector<float> conf_v;
    std::vector<int> cls_v;
    for (int i = 0; i < pr; ++i) {
      float c = pred[i * 6 + 4];
      if (!(c >= opt.conf_threshold) || !std::isfinite(c) || c <= 1e-6f)
        continue;
      float x1 = pred[i * 6 + 0], y1 = pred[i * 6 + 1], x2 = pred[i * 6 + 2], y2 = pred[i * 6 + 3];
      if (!(x2 > x1 + 0.5f) || !(y2 > y1 + 0.5f))
        continue;
      int cid = static_cast<int>(std::lround(pred[i * 6 + 5]));
      xyxy.push_back(x1);
      xyxy.push_back(y1);
      xyxy.push_back(x2);
      xyxy.push_back(y2);
      conf_v.push_back(c);
      cls_v.push_back(cid);
    }
    int n = static_cast<int>(conf_v.size());
    if (n == 0) {
      auto t1 = std::chrono::steady_clock::now();
      return {detections, std::chrono::duration<double, std::milli>(t1 - t0).count(), orig_w,
              orig_h};
    }
    scale_boxes_to_original(xyxy, n, pad_w, pad_h, ratio, orig_w, orig_h);
    std::vector<int> keep = nms_xyxy(xyxy.data(), conf_v.data(), n, opt.iou_threshold);
    int limit = std::min(opt.max_detections, static_cast<int>(keep.size()));
    for (int k = 0; k < limit; ++k) {
      int ii = keep[static_cast<size_t>(k)];
      Detection d;
      d.x1 = xyxy[ii * 4 + 0];
      d.y1 = xyxy[ii * 4 + 1];
      d.x2 = xyxy[ii * 4 + 2];
      d.y2 = xyxy[ii * 4 + 3];
      d.confidence = conf_v[static_cast<size_t>(ii)];
      d.class_id = cls_v[static_cast<size_t>(ii)];
      detections.push_back(d);
    }
  } else {
    int nc = pc - 4;
    if (nc < 1)
      throw std::runtime_error("invalid YOLO output shape (need 4+nc channels)");

    std::vector<float> row_prob(static_cast<size_t>(nc));
    std::vector<float> boxes_masked;
    std::vector<float> conf_v;
    std::vector<int> cls_v;

    for (int i = 0; i < pr; ++i) {
      const float* box = &pred[i * pc];
      const float* cls_raw = box + 4;
      float conf = 0.f;
      int cls_id = 0;
      if (opt.ultralytics_export) {
        class_scores_to_probs(cls_raw, nc, row_prob.data());
        for (int j = 0; j < nc; ++j) {
          if (j == 0 || row_prob[static_cast<size_t>(j)] > conf) {
            conf = row_prob[static_cast<size_t>(j)];
            cls_id = j;
          }
        }
      } else {
        for (int j = 0; j < nc; ++j) {
          float p = sigmoid(cls_raw[j]);
          if (j == 0 || p > conf) {
            conf = p;
            cls_id = j;
          }
        }
      }
      if (conf < opt.conf_threshold)
        continue;
      for (int k = 0; k < 4; ++k)
        boxes_masked.push_back(box[k]);
      conf_v.push_back(conf);
      cls_v.push_back(cls_id);
    }

    int n = static_cast<int>(conf_v.size());
    if (n == 0) {
      auto t1 = std::chrono::steady_clock::now();
      return {detections, std::chrono::duration<double, std::milli>(t1 - t0).count(), orig_w,
              orig_h};
    }

    std::vector<float> xyxy;
    if (opt.ultralytics_export) {
      ultra_xyxy_batch(boxes_masked.data(), n, im, xyxy);
    } else {
      xyxy.resize(static_cast<size_t>(n) * 4);
      for (int i = 0; i < n; ++i) {
        float q[4];
        xywh_to_xyxy_row(boxes_masked.data() + i * 4, q);
        q[0] = std::clamp(q[0], 0.f, im);
        q[2] = std::clamp(q[2], 0.f, im);
        q[1] = std::clamp(q[1], 0.f, im);
        q[3] = std::clamp(q[3], 0.f, im);
        std::memcpy(xyxy.data() + i * 4, q, 4 * sizeof(float));
      }
    }

    std::vector<float> xyxy_f;
    std::vector<float> conf_f;
    std::vector<int> cls_f;
    for (int i = 0; i < n; ++i) {
      float x1 = xyxy[i * 4 + 0], y1 = xyxy[i * 4 + 1], x2 = xyxy[i * 4 + 2], y2 = xyxy[i * 4 + 3];
      if ((x2 > x1 + 0.5f) && (y2 > y1 + 0.5f)) {
        for (int k = 0; k < 4; ++k)
          xyxy_f.push_back(xyxy[i * 4 + k]);
        conf_f.push_back(conf_v[static_cast<size_t>(i)]);
        cls_f.push_back(cls_v[static_cast<size_t>(i)]);
      }
    }
    n = static_cast<int>(conf_f.size());
    if (n == 0) {
      auto t1 = std::chrono::steady_clock::now();
      return {detections, std::chrono::duration<double, std::milli>(t1 - t0).count(), orig_w,
              orig_h};
    }

    scale_boxes_to_original(xyxy_f, n, pad_w, pad_h, ratio, orig_w, orig_h);
    std::vector<int> keep = nms_xyxy(xyxy_f.data(), conf_f.data(), n, opt.iou_threshold);
    int limit = std::min(opt.max_detections, static_cast<int>(keep.size()));
    for (int k = 0; k < limit; ++k) {
      int ii = keep[static_cast<size_t>(k)];
      Detection d;
      d.x1 = xyxy_f[ii * 4 + 0];
      d.y1 = xyxy_f[ii * 4 + 1];
      d.x2 = xyxy_f[ii * 4 + 2];
      d.y2 = xyxy_f[ii * 4 + 3];
      d.confidence = conf_f[static_cast<size_t>(ii)];
      d.class_id = cls_f[static_cast<size_t>(ii)];
      detections.push_back(d);
    }
  }

  auto t1 = std::chrono::steady_clock::now();
  double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return {detections, ms, orig_w, orig_h};
}

YoloSegResult run_yolo_seg_onnx(const std::string& model_path, const std::string& image_path,
                               const YoloOptions& opt,
                               const std::vector<std::string>* class_names) {
  (void)class_names;
  auto t0 = std::chrono::steady_clock::now();

  cv::Mat img = cv::imread(image_path, cv::IMREAD_COLOR);
  if (img.empty())
    throw std::runtime_error("failed to read image: " + image_path);

  int orig_h = img.rows, orig_w = img.cols;
  float pad_w = 0, pad_h = 0, ratio = 1.f;
  int nh = 0, nw = 0;
  cv::Mat lb = letterbox_bgr(img, opt.input_size, pad_w, pad_h, ratio, &nh, &nw);

  std::vector<float> blob;
  bgr_to_nchw01(lb, blob);

  Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "yolo_onnx_cli");
  Ort::SessionOptions session_options;
  session_options.SetIntraOpNumThreads(1);
#ifdef _WIN32
  std::wstring wmodel = std::filesystem::path(model_path).wstring();
  Ort::Session session(env, wmodel.c_str(), session_options);
#else
  Ort::Session session(env, model_path.c_str(), session_options);
#endif

  Ort::AllocatorWithDefaultOptions allocator;
  auto in_name_alloc = session.GetInputNameAllocated(0, allocator);
  const char* input_names[] = {in_name_alloc.get()};

  std::vector<Ort::AllocatedStringPtr> out_name_ptrs;
  std::vector<const char*> output_names;
  size_t n_out = session.GetOutputCount();
  out_name_ptrs.reserve(n_out);
  output_names.reserve(n_out);
  for (size_t i = 0; i < n_out; ++i) {
    out_name_ptrs.push_back(session.GetOutputNameAllocated(i, allocator));
    output_names.push_back(out_name_ptrs.back().get());
  }

  std::vector<int64_t> input_shape = {1, 3, opt.input_size, opt.input_size};
  Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
      mem, blob.data(), blob.size(), input_shape.data(), input_shape.size());

  auto outs = session.Run(Ort::RunOptions{nullptr}, input_names, &input_tensor, 1, output_names.data(),
                          output_names.size());

  struct RawTensor {
    std::vector<int64_t> shape;
    const float* data = nullptr;
  };
  std::vector<RawTensor> three_d;
  std::vector<RawTensor> four_d;
  three_d.reserve(outs.size());
  four_d.reserve(outs.size());

  for (auto& ov : outs) {
    auto ti = ov.GetTensorTypeAndShapeInfo();
    std::vector<int64_t> shape = ti.GetShape();
    const float* data = ov.GetTensorData<float>();
    if (shape.size() == 3)
      three_d.push_back({std::move(shape), data});
    else if (shape.size() == 4)
      four_d.push_back({std::move(shape), data});
  }

  if (four_d.empty())
    throw std::runtime_error(
        "yolo_seg_onnx: ONNX has no 4D prototype output (mask protos). Export a YOLO *segmentation* "
        "model (e.g. yolov8n-seg.pt) with format=onnx.");
  if (three_d.empty())
    throw std::runtime_error("yolo_seg_onnx: ONNX has no 3D prediction tensor.");

  size_t best_pi = 0;
  int best_score = -1;
  int best_area = -1;
  for (size_t i = 0; i < four_d.size(); ++i) {
    const auto& shp = four_d[i].shape;
    int s1 = proto_pick_tuple(shp);
    int area = (shp.size() == 4) ? static_cast<int>(shp[2] * shp[3]) : 0;
    if (s1 > best_score || (s1 == best_score && area > best_area)) {
      best_score = s1;
      best_area = area;
      best_pi = i;
    }
  }

  size_t best_ti = 0;
  int best_pred = -1;
  for (size_t i = 0; i < three_d.size(); ++i) {
    int s = pred_pick_score(three_d[i].shape);
    if (s > best_pred) {
      best_pred = s;
      best_ti = i;
    }
  }

  const RawTensor& proto_t = four_d[best_pi];
  const std::vector<int64_t>& pshape = proto_t.shape;
  if (pshape.size() != 4)
    throw std::runtime_error("yolo_seg_onnx: internal error (proto shape)");
  int64_t nm64 = pshape[1];
  int mh = static_cast<int>(pshape[2]);
  int mw = static_cast<int>(pshape[3]);
  int nm = static_cast<int>(nm64);
  const float* proto_data = proto_t.data;
  std::vector<float> protos_vec(static_cast<size_t>(nm) * mh * mw);
  std::memcpy(protos_vec.data(), proto_data, protos_vec.size() * sizeof(float));

  const RawTensor& pred_t = three_d[best_ti];
  std::vector<float> pred_flat;
  int pr = 0, pc = 0;
  flatten_predictions(pred_t.data, pred_t.shape, pred_flat, pr, pc);
  if (pc < 4 + nm + 1)
    throw std::runtime_error("yolo_seg_onnx: prediction width " + std::to_string(pc) +
                             " too small for nm=" + std::to_string(nm));

  int nc = pc - 4 - nm;
  if (nc < 1)
    throw std::runtime_error("yolo_seg_onnx: invalid channel layout C=" + std::to_string(pc) +
                             ", nm=" + std::to_string(nm));

  const float im = static_cast<float>(opt.input_size);
  std::vector<float> row_prob(static_cast<size_t>(nc));
  std::vector<float> boxes_masked;
  std::vector<float> conf_v;
  std::vector<int> cls_v;
  std::vector<float> mask_nm;

  for (int i = 0; i < pr; ++i) {
    const float* row = pred_flat.data() + static_cast<size_t>(i) * pc;
    const float* cls_raw = row + 4;
    float conf = 0.f;
    int cls_id = 0;
    if (opt.ultralytics_export) {
      class_scores_to_probs(cls_raw, nc, row_prob.data());
      for (int j = 0; j < nc; ++j) {
        if (j == 0 || row_prob[static_cast<size_t>(j)] > conf) {
          conf = row_prob[static_cast<size_t>(j)];
          cls_id = j;
        }
      }
    } else {
      for (int j = 0; j < nc; ++j) {
        float p = sigmoid(cls_raw[j]);
        if (j == 0 || p > conf) {
          conf = p;
          cls_id = j;
        }
      }
    }
    if (conf < opt.conf_threshold)
      continue;
    for (int k = 0; k < 4; ++k)
      boxes_masked.push_back(row[k]);
    conf_v.push_back(conf);
    cls_v.push_back(cls_id);
    const float* mc = row + 4 + nc;
    for (int k = 0; k < nm; ++k)
      mask_nm.push_back(mc[k]);
  }

  int n = static_cast<int>(conf_v.size());
  YoloSegResult empty_ret;
  empty_ret.orig_width = orig_w;
  empty_ret.orig_height = orig_h;
  empty_ret.mask_grid_h = mh;
  empty_ret.mask_grid_w = mw;
  if (n == 0) {
    auto t1 = std::chrono::steady_clock::now();
    empty_ret.latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return empty_ret;
  }

  std::vector<float> xyxy;
  if (opt.ultralytics_export) {
    ultra_xyxy_batch(boxes_masked.data(), n, im, xyxy);
  } else {
    xyxy.resize(static_cast<size_t>(n) * 4);
    for (int i = 0; i < n; ++i) {
      float q[4];
      xywh_to_xyxy_row(boxes_masked.data() + i * 4, q);
      q[0] = std::clamp(q[0], 0.f, im);
      q[2] = std::clamp(q[2], 0.f, im);
      q[1] = std::clamp(q[1], 0.f, im);
      q[3] = std::clamp(q[3], 0.f, im);
      std::memcpy(xyxy.data() + i * 4, q, 4 * sizeof(float));
    }
  }

  std::vector<float> xyxy_f;
  std::vector<float> conf_f;
  std::vector<int> cls_f;
  std::vector<float> mask_f;
  for (int i = 0; i < n; ++i) {
    float x1 = xyxy[i * 4 + 0], y1 = xyxy[i * 4 + 1], x2 = xyxy[i * 4 + 2], y2 = xyxy[i * 4 + 3];
    if ((x2 > x1 + 0.5f) && (y2 > y1 + 0.5f)) {
      for (int k = 0; k < 4; ++k)
        xyxy_f.push_back(xyxy[i * 4 + k]);
      conf_f.push_back(conf_v[static_cast<size_t>(i)]);
      cls_f.push_back(cls_v[static_cast<size_t>(i)]);
      for (int k = 0; k < nm; ++k)
        mask_f.push_back(mask_nm[static_cast<size_t>(i) * nm + k]);
    }
  }
  n = static_cast<int>(conf_f.size());
  if (n == 0) {
    auto t1 = std::chrono::steady_clock::now();
    empty_ret.latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return empty_ret;
  }

  scale_boxes_to_original(xyxy_f, n, pad_w, pad_h, ratio, orig_w, orig_h);
  std::vector<int> keep = nms_xyxy(xyxy_f.data(), conf_f.data(), n, opt.iou_threshold);
  int limit = std::min(opt.max_detections, static_cast<int>(keep.size()));
  if (limit <= 0) {
    auto t1 = std::chrono::steady_clock::now();
    empty_ret.latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return empty_ret;
  }

  std::vector<float> coef_k(static_cast<size_t>(limit) * nm);
  std::vector<float> xyxy_k(static_cast<size_t>(limit) * 4);
  std::vector<float> conf_k(static_cast<size_t>(limit));
  std::vector<int> cls_k(static_cast<size_t>(limit));
  for (int ki = 0; ki < limit; ++ki) {
    int ii = keep[static_cast<size_t>(ki)];
    std::memcpy(coef_k.data() + static_cast<size_t>(ki) * nm, mask_f.data() + static_cast<size_t>(ii) * nm,
                static_cast<size_t>(nm) * sizeof(float));
    std::memcpy(xyxy_k.data() + static_cast<size_t>(ki) * 4, xyxy_f.data() + static_cast<size_t>(ii) * 4,
                4 * sizeof(float));
    conf_k[static_cast<size_t>(ki)] = conf_f[static_cast<size_t>(ii)];
    cls_k[static_cast<size_t>(ki)] = cls_f[static_cast<size_t>(ii)];
  }

  std::vector<cv::Mat> masks_u8 = instance_masks_fullres(
      coef_k.data(), limit, nm, protos_vec.data(), mh, mw, xyxy_k.data(), orig_h, orig_w, pad_w, pad_h,
      ratio, nh, nw, opt.input_size, opt.mask_threshold);

  std::vector<SegDetection> detections;
  detections.reserve(static_cast<size_t>(limit));
  for (int ki = 0; ki < limit; ++ki) {
    SegDetection d;
    d.x1 = xyxy_k[static_cast<size_t>(ki) * 4 + 0];
    d.y1 = xyxy_k[static_cast<size_t>(ki) * 4 + 1];
    d.x2 = xyxy_k[static_cast<size_t>(ki) * 4 + 2];
    d.y2 = xyxy_k[static_cast<size_t>(ki) * 4 + 3];
    d.confidence = conf_k[static_cast<size_t>(ki)];
    d.class_id = cls_k[static_cast<size_t>(ki)];
    d.mask_area_px = 0;
    if (ki < static_cast<int>(masks_u8.size()) && !masks_u8[static_cast<size_t>(ki)].empty())
      d.mask_area_px = cv::countNonZero(masks_u8[static_cast<size_t>(ki)]);
    detections.push_back(d);
  }

  auto t1 = std::chrono::steady_clock::now();
  double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  return {std::move(detections), std::move(masks_u8), ms, orig_w, orig_h, mh, mw};
}

}  // namespace glue_yolo
