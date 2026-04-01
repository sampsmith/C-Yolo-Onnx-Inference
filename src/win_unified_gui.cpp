#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <shellapi.h>

#include "glue_yolo_run.hpp"
#include "win_gui_helpers.hpp"
#include "win_interactive.hpp"

#include <cstdio>
#include <exception>
#include <filesystem>
#include <string>

namespace fs = std::filesystem;

namespace {

enum : int {
  CID_MODEL_ED = 2000,
  CID_MODEL_BTN,
  CID_IMAGE_ED,
  CID_IMAGE_BTN,
  CID_USE_LABELS,
  CID_CLASSES_ED,
  CID_CLASSES_BTN,
  CID_OUT_ED,
  CID_OUT_BTN,
  CID_RADIO_DET,
  CID_RADIO_SEG,
  CID_CONF,
  CID_IOU,
  CID_SIZE,
  CID_MAX,
  CID_MASK_LBL,
  CID_MASK,
  CID_RUN,
  CID_OPEN_OUT,
  CID_PREVIEW_IN,
  CID_PREVIEW_OUT,
  CID_JSON_ED,
  CID_STATUS,
};

constexpr int kPrevW = 400;
constexpr int kPrevH = 280;

struct AppState {
  HWND main = nullptr;
  HWND e_model = nullptr;
  HWND e_image = nullptr;
  HWND chk_labels = nullptr;
  HWND e_classes = nullptr;
  HWND e_out = nullptr;
  HWND r_det = nullptr;
  HWND r_seg = nullptr;
  HWND e_conf = nullptr;
  HWND e_iou = nullptr;
  HWND e_size = nullptr;
  HWND e_max = nullptr;
  HWND lbl_mask = nullptr;
  HWND e_mask = nullptr;
  HWND prev_in = nullptr;
  HWND prev_out = nullptr;
  HBITMAP bm_in = nullptr;
  HBITMAP bm_out = nullptr;
  HWND e_json = nullptr;
  HWND status = nullptr;
};

static void show_mask_controls(AppState* st, bool seg) {
  const int sw = seg ? SW_SHOW : SW_HIDE;
  ShowWindow(st->lbl_mask, sw);
  ShowWindow(st->e_mask, sw);
}

static bool is_seg_mode(const AppState* st) {
  return SendMessageW(st->r_seg, BM_GETCHECK, 0, 0) == BST_CHECKED;
}

static void refresh_input_preview(AppState* st) {
  const std::string path = get_window_text_utf8(st->e_image);
  if (path.empty()) {
    gui_static_set_bitmap(st->prev_in, &st->bm_in, nullptr);
    return;
  }
  cv::Mat raw = gui_imread_utf8_path(path);
  if (raw.empty()) {
    gui_static_set_bitmap(st->prev_in, &st->bm_in, nullptr);
    return;
  }
  cv::Mat prev = gui_fit_preview_canvas(raw, kPrevW, kPrevH);
  HBITMAP hb = gui_mat_bgr_to_hbitmap_24(prev);
  gui_static_set_bitmap(st->prev_in, &st->bm_in, hb);
}

static void refresh_output_preview(AppState* st, const std::string& annotated_path) {
  cv::Mat raw = gui_imread_utf8_path(annotated_path);
  if (raw.empty()) {
    gui_static_set_bitmap(st->prev_out, &st->bm_out, nullptr);
    return;
  }
  cv::Mat prev = gui_fit_preview_canvas(raw, kPrevW, kPrevH);
  HBITMAP hb = gui_mat_bgr_to_hbitmap_24(prev);
  gui_static_set_bitmap(st->prev_out, &st->bm_out, hb);
}

static float parse_float_ed(HWND ed, float def) {
  try {
    const std::string s = get_window_text_utf8(ed);
    if (s.empty())
      return def;
    return std::stof(s);
  } catch (...) {
    return def;
  }
}

static int parse_int_ed(HWND ed, int def) {
  try {
    const std::string s = get_window_text_utf8(ed);
    if (s.empty())
      return def;
    return std::stoi(s);
  } catch (...) {
    return def;
  }
}

static void on_run(AppState* st) {
  const std::string model = get_window_text_utf8(st->e_model);
  const std::string image = get_window_text_utf8(st->e_image);
  const std::string out_dir = get_window_text_utf8(st->e_out);
  if (model.empty() || image.empty() || out_dir.empty()) {
    MessageBoxW(st->main, L"Set model, image, and output folder.", L"yolo_onnx_cli", MB_ICONWARNING);
    return;
  }
  std::string classes;
  if (SendMessageW(st->chk_labels, BM_GETCHECK, 0, 0) == BST_CHECKED)
    classes = get_window_text_utf8(st->e_classes);

  glue_yolo::YoloPipelineMode pipeline_mode =
      is_seg_mode(st) ? glue_yolo::YoloPipelineMode::Segmentation : glue_yolo::YoloPipelineMode::Detection;

  glue_yolo::YoloOptions opt{};
  opt.conf_threshold = parse_float_ed(st->e_conf, 0.25f);
  opt.iou_threshold = parse_float_ed(st->e_iou, 0.45f);
  opt.input_size = parse_int_ed(st->e_size, 640);
  opt.max_detections = parse_int_ed(st->e_max, 300);
  opt.mask_threshold = parse_float_ed(st->e_mask, 0.5f);

  if (opt.conf_threshold < 0.f || opt.conf_threshold > 1.f || opt.iou_threshold < 0.f || opt.iou_threshold > 1.f) {
    MessageBoxW(st->main, L"Confidence and IoU must be between 0 and 1.", L"yolo_onnx_cli", MB_ICONWARNING);
    return;
  }
  if (opt.input_size < 32 || opt.input_size > 4096 || opt.max_detections < 1 || opt.max_detections > 10000) {
    MessageBoxW(st->main, L"Check input size and max detections.", L"yolo_onnx_cli", MB_ICONWARNING);
    return;
  }
  if (pipeline_mode == glue_yolo::YoloPipelineMode::Segmentation &&
      (opt.mask_threshold < 0.f || opt.mask_threshold > 1.f)) {
    MessageBoxW(st->main, L"Mask threshold must be 0–1.", L"yolo_onnx_cli", MB_ICONWARNING);
    return;
  }

  std::error_code ec;
  fs::create_directories(out_dir, ec);
  if (ec) {
    MessageBoxW(st->main, L"Could not create output folder.", L"yolo_onnx_cli", MB_ICONERROR);
    return;
  }

  fs::path img_path(image);
  std::string stem = img_path.stem().string();
  if (stem.empty())
    stem = "output";

  const std::string out_image =
      (fs::path(out_dir) / (stem + "_annotated.jpg")).string();
  const std::string out_json = (fs::path(out_dir) / (stem + (pipeline_mode == glue_yolo::YoloPipelineMode::Segmentation
                                                                  ? "_segmentation.json"
                                                                  : "_detections.json")))
                                   .string();

  set_window_text_utf8(st->status, "Running inference...");
  UpdateWindow(st->main);

  try {
    const int code =
        glue_yolo::run_pipeline(model, image, classes, out_image, out_json, opt, false, false, pipeline_mode);
    if (code != 0) {
      set_window_text_utf8(st->status, "Inference failed.");
      set_window_text_utf8(st->e_json, out_json);
      MessageBoxW(st->main, L"run_pipeline returned an error.", L"yolo_onnx_cli", MB_ICONWARNING);
      return;
    }
  } catch (const std::exception& e) {
    std::string msg = std::string("Error: ") + e.what();
    MessageBoxA(st->main, msg.c_str(), "yolo_onnx_cli", MB_ICONERROR);
    set_window_text_utf8(st->status, "Failed.");
    return;
  }

  set_window_text_utf8(st->e_json, out_json);
  set_window_text_utf8(st->status, "Done. Output image + JSON written.");
  refresh_output_preview(st, out_image);
}

static LRESULT CALLBACK MainWndProc(HWND h, UINT msg, WPARAM wp, LPARAM lp) {
  AppState* st = reinterpret_cast<AppState*>(GetWindowLongPtrW(h, GWLP_USERDATA));
  switch (msg) {
    case WM_NCCREATE:
      SetWindowLongPtrW(h, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(reinterpret_cast<CREATESTRUCTW*>(lp)->lpCreateParams));
      return TRUE;
    case WM_CREATE: {
      st = reinterpret_cast<AppState*>(GetWindowLongPtrW(h, GWLP_USERDATA));
      st->main = h;
      HINSTANCE inst = GetModuleHandleW(nullptr);
      const int lx = 12;
      int y = 10;
      const int labw = 78;
      const int edw = 700;
      auto lbl = [&](const wchar_t* t, int yy) {
        CreateWindowW(L"STATIC", t, WS_CHILD | WS_VISIBLE, lx, yy + 3, labw, 18, h, nullptr, inst, nullptr);
      };
      auto row_edit_btn = [&](const wchar_t* label, int id_ed, int id_btn, int yy) {
        lbl(label, yy);
        CreateWindowW(L"EDIT", L"", WS_CHILD | WS_VISIBLE | WS_BORDER | ES_AUTOHSCROLL, lx + labw + 4, yy, edw, 22, h,
                      reinterpret_cast<HMENU>(static_cast<INT_PTR>(id_ed)), inst, nullptr);
        CreateWindowW(L"BUTTON", L"Browse…", WS_CHILD | WS_VISIBLE, lx + labw + 8 + edw, yy - 1, 88, 24, h,
                      reinterpret_cast<HMENU>(static_cast<INT_PTR>(id_btn)), inst, nullptr);
      };
      row_edit_btn(L"Model", CID_MODEL_ED, CID_MODEL_BTN, y);
      st->e_model = GetDlgItem(h, CID_MODEL_ED);
      y += 34;
      row_edit_btn(L"Image", CID_IMAGE_ED, CID_IMAGE_BTN, y);
      st->e_image = GetDlgItem(h, CID_IMAGE_ED);
      y += 34;
      lbl(L"Labels", y);
      st->chk_labels = CreateWindowW(
          L"BUTTON", L"Use class names file", WS_CHILD | WS_VISIBLE | BS_AUTOCHECKBOX, lx + labw + 4, y, 180, 22, h,
          reinterpret_cast<HMENU>(static_cast<INT_PTR>(CID_USE_LABELS)), inst, nullptr);
      CreateWindowW(L"EDIT", L"", WS_CHILD | WS_VISIBLE | WS_BORDER | ES_AUTOHSCROLL, lx + labw + 200, y, edw - 196, 22,
                    h, reinterpret_cast<HMENU>(static_cast<INT_PTR>(CID_CLASSES_ED)), inst, nullptr);
      CreateWindowW(L"BUTTON", L"Browse…", WS_CHILD | WS_VISIBLE | WS_DISABLED, lx + labw + 8 + edw, y - 1, 88, 24, h,
                    reinterpret_cast<HMENU>(static_cast<INT_PTR>(CID_CLASSES_BTN)), inst, nullptr);
      st->e_classes = GetDlgItem(h, CID_CLASSES_ED);
      y += 34;
      row_edit_btn(L"Output", CID_OUT_ED, CID_OUT_BTN, y);
      st->e_out = GetDlgItem(h, CID_OUT_ED);
      set_window_text_utf8(st->e_out, (fs::current_path() / "yolo_onnx_output").string());
      y += 40;
      CreateWindowW(L"BUTTON", L"Detection", WS_CHILD | WS_VISIBLE | BS_AUTORADIOBUTTON | WS_GROUP, lx, y, 110, 22, h,
                    reinterpret_cast<HMENU>(static_cast<INT_PTR>(CID_RADIO_DET)), inst, nullptr);
      CreateWindowW(L"BUTTON", L"Segmentation", WS_CHILD | WS_VISIBLE | BS_AUTORADIOBUTTON, lx + 120, y, 120, 22, h,
                    reinterpret_cast<HMENU>(static_cast<INT_PTR>(CID_RADIO_SEG)), inst, nullptr);
      st->r_det = GetDlgItem(h, CID_RADIO_DET);
      st->r_seg = GetDlgItem(h, CID_RADIO_SEG);
      SendMessageW(st->r_det, BM_SETCHECK, BST_CHECKED, 0);
      y += 36;
      lbl(L"Conf", y);
      CreateWindowW(L"EDIT", L"0.25", WS_CHILD | WS_VISIBLE | WS_BORDER | ES_AUTOHSCROLL, lx + 40, y, 56, 22, h,
                    reinterpret_cast<HMENU>(static_cast<INT_PTR>(CID_CONF)), inst, nullptr);
      CreateWindowW(L"STATIC", L"IoU", WS_CHILD | WS_VISIBLE, lx + 110, y + 3, 28, 18, h, nullptr, inst, nullptr);
      CreateWindowW(L"EDIT", L"0.45", WS_CHILD | WS_VISIBLE | WS_BORDER | ES_AUTOHSCROLL, lx + 140, y, 56, 22, h,
                    reinterpret_cast<HMENU>(static_cast<INT_PTR>(CID_IOU)), inst, nullptr);
      CreateWindowW(L"STATIC", L"Size", WS_CHILD | WS_VISIBLE, lx + 210, y + 3, 36, 18, h, nullptr, inst, nullptr);
      CreateWindowW(L"EDIT", L"640", WS_CHILD | WS_VISIBLE | WS_BORDER | ES_AUTOHSCROLL, lx + 248, y, 56, 22, h,
                    reinterpret_cast<HMENU>(static_cast<INT_PTR>(CID_SIZE)), inst, nullptr);
      CreateWindowW(L"STATIC", L"Max det", WS_CHILD | WS_VISIBLE, lx + 318, y + 3, 52, 18, h, nullptr, inst, nullptr);
      CreateWindowW(L"EDIT", L"300", WS_CHILD | WS_VISIBLE | WS_BORDER | ES_AUTOHSCROLL, lx + 372, y, 56, 22, h,
                    reinterpret_cast<HMENU>(static_cast<INT_PTR>(CID_MAX)), inst, nullptr);
      st->lbl_mask = CreateWindowW(L"STATIC", L"Mask", WS_CHILD | WS_VISIBLE, lx + 442, y + 3, 40, 18, h, nullptr, inst,
                                   nullptr);
      CreateWindowW(L"EDIT", L"0.5", WS_CHILD | WS_VISIBLE | WS_BORDER | ES_AUTOHSCROLL, lx + 478, y, 56, 22, h,
                    reinterpret_cast<HMENU>(static_cast<INT_PTR>(CID_MASK)), inst, nullptr);
      st->e_conf = GetDlgItem(h, CID_CONF);
      st->e_iou = GetDlgItem(h, CID_IOU);
      st->e_size = GetDlgItem(h, CID_SIZE);
      st->e_max = GetDlgItem(h, CID_MAX);
      st->e_mask = GetDlgItem(h, CID_MASK);
      show_mask_controls(st, false);
      y += 38;
      CreateWindowW(L"BUTTON", L"Run", WS_CHILD | WS_VISIBLE | BS_DEFPUSHBUTTON, lx, y, 96, 30, h,
                    reinterpret_cast<HMENU>(static_cast<INT_PTR>(CID_RUN)), inst, nullptr);
      CreateWindowW(L"BUTTON", L"Open output folder", WS_CHILD | WS_VISIBLE, lx + 108, y, 160, 30, h,
                    reinterpret_cast<HMENU>(static_cast<INT_PTR>(CID_OPEN_OUT)), inst, nullptr);
      st->status =
          CreateWindowW(L"STATIC", L"Ready", WS_CHILD | WS_VISIBLE, lx + 280, y + 6, 520, 22, h,
                        reinterpret_cast<HMENU>(static_cast<INT_PTR>(CID_STATUS)), inst, nullptr);
      y += 44;
      CreateWindowW(L"STATIC", L"Input preview", WS_CHILD | WS_VISIBLE, lx, y, 120, 18, h, nullptr, inst, nullptr);
      CreateWindowW(L"STATIC", L"Result preview", WS_CHILD | WS_VISIBLE, lx + kPrevW + 24, y, 120, 18, h, nullptr,
                    inst, nullptr);
      y += 20;
      st->prev_in = CreateWindowW(L"STATIC", L"", WS_CHILD | WS_VISIBLE | SS_BITMAP | SS_CENTERIMAGE | WS_BORDER, lx,
                                  y, kPrevW, kPrevH, h, reinterpret_cast<HMENU>(static_cast<INT_PTR>(CID_PREVIEW_IN)),
                                  inst, nullptr);
      st->prev_out =
          CreateWindowW(L"STATIC", L"", WS_CHILD | WS_VISIBLE | SS_BITMAP | SS_CENTERIMAGE | WS_BORDER,
                        lx + kPrevW + 24, y, kPrevW, kPrevH, h,
                        reinterpret_cast<HMENU>(static_cast<INT_PTR>(CID_PREVIEW_OUT)), inst, nullptr);
      y += kPrevH + 12;
      CreateWindowW(L"STATIC", L"JSON file", WS_CHILD | WS_VISIBLE, lx, y + 3, labw, 18, h, nullptr, inst, nullptr);
      st->e_json = CreateWindowW(
          L"EDIT", L"", WS_CHILD | WS_VISIBLE | WS_BORDER | ES_AUTOHSCROLL | ES_READONLY, lx + labw + 4, y, edw + 88, 22,
          h, reinterpret_cast<HMENU>(static_cast<INT_PTR>(CID_JSON_ED)), inst, nullptr);
      return 0;
    }
    case WM_COMMAND: {
      const int id = LOWORD(wp);
      const int code = HIWORD(wp);
      st = reinterpret_cast<AppState*>(GetWindowLongPtrW(h, GWLP_USERDATA));
      if (id == CID_MODEL_BTN && code == BN_CLICKED) {
        std::string p;
        if (gui_pick_open_file(h, L"YOLO ONNX model", L"ONNX\0*.onnx\0All\0*.*\0\0", p))
          set_window_text_utf8(st->e_model, p);
        return 0;
      }
      if (id == CID_IMAGE_BTN && code == BN_CLICKED) {
        std::string p;
        if (gui_pick_open_file(h, L"Image", L"Images\0*.jpg;*.jpeg;*.png;*.bmp;*.webp\0All\0*.*\0\0", p)) {
          set_window_text_utf8(st->e_image, p);
          refresh_input_preview(st);
        }
        return 0;
      }
      if (id == CID_CLASSES_BTN && code == BN_CLICKED) {
        std::string p;
        if (gui_pick_open_file(h, L"Class names", L"Text\0*.txt\0All\0*.*\0\0", p))
          set_window_text_utf8(st->e_classes, p);
        return 0;
      }
      if (id == CID_OUT_BTN && code == BN_CLICKED) {
        std::string p;
        if (gui_pick_folder(h, L"Output folder", p))
          set_window_text_utf8(st->e_out, p);
        return 0;
      }
      if (id == CID_USE_LABELS && code == BN_CLICKED) {
        const bool on = SendMessageW(st->chk_labels, BM_GETCHECK, 0, 0) == BST_CHECKED;
        EnableWindow(st->e_classes, on ? TRUE : FALSE);
        EnableWindow(GetDlgItem(h, CID_CLASSES_BTN), on ? TRUE : FALSE);
        return 0;
      }
      if (id == CID_RADIO_DET && code == BN_CLICKED) {
        SendMessageW(st->r_seg, BM_SETCHECK, BST_UNCHECKED, 0);
        show_mask_controls(st, false);
        return 0;
      }
      if (id == CID_RADIO_SEG && code == BN_CLICKED) {
        SendMessageW(st->r_det, BM_SETCHECK, BST_UNCHECKED, 0);
        show_mask_controls(st, true);
        return 0;
      }
      if (id == CID_RUN && code == BN_CLICKED) {
        on_run(st);
        return 0;
      }
      if (id == CID_OPEN_OUT && code == BN_CLICKED) {
        const std::string dir = get_window_text_utf8(st->e_out);
        if (!dir.empty()) {
          std::wstring w = utf8_to_wide(dir);
          ShellExecuteW(h, L"open", w.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        }
        return 0;
      }
      if ((id == CID_IMAGE_ED || id == CID_MODEL_ED) && code == EN_CHANGE && st) {
        if (id == CID_IMAGE_ED)
          refresh_input_preview(st);
        return 0;
      }
      break;
    }
    case WM_DESTROY:
      st = reinterpret_cast<AppState*>(GetWindowLongPtrW(h, GWLP_USERDATA));
      if (st) {
        gui_static_set_bitmap(st->prev_in, &st->bm_in, nullptr);
        gui_static_set_bitmap(st->prev_out, &st->bm_out, nullptr);
      }
      PostQuitMessage(0);
      return 0;
    default:
      break;
  }
  return DefWindowProcW(h, msg, wp, lp);
}

}  // namespace

int run_windows_interactive_mode(const char* argv0) {
  (void)argv0;
  FreeConsole();

  static AppState app_state;
  const wchar_t* cls = L"GlueYoloOnnxUnifiedGui";
  WNDCLASSW wc = {};
  wc.lpfnWndProc = MainWndProc;
  wc.hInstance = GetModuleHandleW(nullptr);
  wc.lpszClassName = cls;
  wc.hbrBackground = reinterpret_cast<HBRUSH>(COLOR_WINDOW + 1);
  wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
  wc.style = CS_HREDRAW | CS_VREDRAW;
  if (!RegisterClassW(&wc) && GetLastError() != ERROR_CLASS_ALREADY_EXISTS)
    return 1;

  RECT r = {};
  SystemParametersInfoW(SPI_GETWORKAREA, 0, &r, 0);
  const int ww = 960;
  const int wh = 640;
  const int x = r.left + ((r.right - r.left) - ww) / 2;
  const int y = r.top + ((r.bottom - r.top) - wh) / 2;
  HWND hwnd = CreateWindowExW(WS_EX_APPWINDOW, cls, L"yolo_onnx_cli — YOLO ONNX", WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN,
                              x, y, ww, wh, nullptr, nullptr, GetModuleHandleW(nullptr), &app_state);
  if (!hwnd)
    return 1;
  ShowWindow(hwnd, SW_SHOW);
  UpdateWindow(hwnd);

  MSG msg = {};
  while (GetMessageW(&msg, nullptr, 0, 0)) {
    TranslateMessage(&msg);
    DispatchMessageW(&msg);
  }
  return static_cast<int>(msg.wParam);
}

#endif
