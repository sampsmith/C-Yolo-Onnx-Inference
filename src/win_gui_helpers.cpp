#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include "win_gui_helpers.hpp"

#include <commdlg.h>
#include <shlobj.h>
#include <shobjidl.h>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <vector>

namespace fs = std::filesystem;

std::wstring utf8_to_wide(const std::string& utf8) {
  if (utf8.empty())
    return {};
  int n = MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, nullptr, 0);
  if (n <= 0)
    return {};
  std::wstring w(static_cast<size_t>(n - 1), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, utf8.c_str(), -1, w.data(), n);
  return w;
}

std::string wide_to_utf8(const std::wstring& w) {
  if (w.empty())
    return {};
  int n = WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, nullptr, 0, nullptr, nullptr);
  if (n <= 0)
    return {};
  std::string s(static_cast<size_t>(n - 1), '\0');
  WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, s.data(), n, nullptr, nullptr);
  return s;
}

void set_window_text_utf8(HWND h, const std::string& utf8) {
  if (!h)
    return;
  SetWindowTextW(h, utf8_to_wide(utf8).c_str());
}

std::string get_window_text_utf8(HWND h) {
  if (!h)
    return {};
  const int n = GetWindowTextLengthW(h);
  if (n <= 0)
    return {};
  std::wstring w(static_cast<size_t>(n) + 1, L'\0');
  GetWindowTextW(h, w.data(), n + 1);
  w.resize(static_cast<size_t>(n));
  return wide_to_utf8(w);
}

bool gui_pick_open_file(HWND owner, const wchar_t* title, const wchar_t* filter, std::string& out_utf8) {
  wchar_t buf[32768] = {};
  OPENFILENAMEW ofn = {};
  ofn.lStructSize = sizeof(ofn);
  ofn.hwndOwner = owner ? owner : GetForegroundWindow();
  ofn.lpstrFile = buf;
  ofn.nMaxFile = static_cast<DWORD>(std::size(buf));
  ofn.lpstrFilter = filter;
  ofn.nFilterIndex = 1;
  ofn.lpstrTitle = title;
  ofn.Flags = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR | OFN_EXPLORER;
  if (!GetOpenFileNameW(&ofn))
    return false;
  out_utf8 = wide_to_utf8(buf);
  return !out_utf8.empty();
}

bool gui_pick_folder(HWND owner, const wchar_t* title, std::string& out_utf8) {
  HRESULT hr = CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
  const bool co_init = SUCCEEDED(hr) || hr == S_FALSE;
  if (FAILED(hr) && hr != RPC_E_CHANGED_MODE)
    return false;

  IFileOpenDialog* pfd = nullptr;
  hr = CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_ALL, IID_PPV_ARGS(&pfd));
  if (FAILED(hr)) {
    if (co_init)
      CoUninitialize();
    return false;
  }
  DWORD opts = 0;
  pfd->GetOptions(&opts);
  pfd->SetOptions(opts | FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM | FOS_PATHMUSTEXIST);
  pfd->SetTitle(title);
  hr = pfd->Show(owner);
  if (FAILED(hr)) {
    pfd->Release();
    if (co_init)
      CoUninitialize();
    return false;
  }
  IShellItem* psi = nullptr;
  hr = pfd->GetResult(&psi);
  pfd->Release();
  if (FAILED(hr) || !psi) {
    if (co_init)
      CoUninitialize();
    return false;
  }
  PWSTR path = nullptr;
  hr = psi->GetDisplayName(SIGDN_FILESYSPATH, &path);
  psi->Release();
  if (FAILED(hr) || !path) {
    if (co_init)
      CoUninitialize();
    return false;
  }
  out_utf8 = wide_to_utf8(path);
  CoTaskMemFree(path);
  if (co_init)
    CoUninitialize();
  return !out_utf8.empty();
}

cv::Mat gui_imread_utf8_path(const std::string& utf8_path) {
  try {
    std::ifstream f(fs::u8path(utf8_path), std::ios::binary);
    if (!f)
      return {};
    std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (buf.empty())
      return {};
    return cv::imdecode(buf, cv::IMREAD_COLOR);
  } catch (...) {
    return {};
  }
}

cv::Mat gui_fit_preview_canvas(const cv::Mat& src_bgr, int box_w, int box_h) {
  if (src_bgr.empty() || src_bgr.type() != CV_8UC3)
    return {};
  const double sx = box_w / static_cast<double>(src_bgr.cols);
  const double sy = box_h / static_cast<double>(src_bgr.rows);
  const double s = (std::min)({sx, sy, 1.0});
  cv::Mat scaled;
  cv::resize(src_bgr, scaled, cv::Size(), s, s, cv::INTER_AREA);
  cv::Mat canvas(box_h, box_w, CV_8UC3, cv::Scalar(48, 48, 48));
  const int x0 = (box_w - scaled.cols) / 2;
  const int y0 = (box_h - scaled.rows) / 2;
  scaled.copyTo(canvas(cv::Rect(x0, y0, scaled.cols, scaled.rows)));
  return canvas;
}

HBITMAP gui_mat_bgr_to_hbitmap_24(const cv::Mat& bgr) {
  if (bgr.empty() || bgr.type() != CV_8UC3)
    return nullptr;
  cv::Mat rgb;
  cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
  const int w = rgb.cols;
  const int h = rgb.rows;
  BITMAPINFOHEADER bi = {};
  bi.biSize = sizeof(bi);
  bi.biWidth = w;
  bi.biHeight = -h;
  bi.biPlanes = 1;
  bi.biBitCount = 24;
  bi.biCompression = BI_RGB;
  BITMAPINFO binfo = {};
  binfo.bmiHeader = bi;
  HDC hdc = GetDC(nullptr);
  void* bits = nullptr;
  HBITMAP hbmp = CreateDIBSection(hdc, &binfo, DIB_RGB_COLORS, &bits, nullptr, 0);
  ReleaseDC(nullptr, hdc);
  if (!hbmp || !bits)
    return nullptr;
  const int dib_stride = ((w * 24 + 31) / 32) * 4;
  for (int row = 0; row < h; ++row) {
    const auto* src = rgb.ptr<std::uint8_t>(row);
    auto* dst = static_cast<std::uint8_t*>(bits) + row * dib_stride;
    std::memcpy(dst, src, static_cast<size_t>(w) * 3u);
    const int pad = dib_stride - w * 3;
    if (pad > 0)
      std::memset(dst + w * 3, 0, static_cast<size_t>(pad));
  }
  return hbmp;
}

void gui_static_set_bitmap(HWND hwnd_static, HBITMAP* storage, HBITMAP new_bmp) {
  if (!hwnd_static)
    return;
  HBITMAP old = reinterpret_cast<HBITMAP>(
      SendMessageW(hwnd_static, STM_SETIMAGE, IMAGE_BITMAP, reinterpret_cast<LPARAM>(new_bmp)));
  if (old)
    DeleteObject(old);
  if (storage)
    *storage = new_bmp;
}

#endif
