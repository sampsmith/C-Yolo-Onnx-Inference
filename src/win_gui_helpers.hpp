#pragma once

#ifdef _WIN32

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

#include <opencv2/core.hpp>

#include <string>

std::wstring utf8_to_wide(const std::string& utf8);
std::string wide_to_utf8(const std::wstring& w);
void set_window_text_utf8(HWND h, const std::string& utf8);
std::string get_window_text_utf8(HWND h);

bool gui_pick_open_file(HWND owner, const wchar_t* title, const wchar_t* filter, std::string& out_utf8);
bool gui_pick_folder(HWND owner, const wchar_t* title, std::string& out_utf8);

cv::Mat gui_imread_utf8_path(const std::string& utf8_path);
cv::Mat gui_fit_preview_canvas(const cv::Mat& src_bgr, int box_w, int box_h);
HBITMAP gui_mat_bgr_to_hbitmap_24(const cv::Mat& bgr);
void gui_static_set_bitmap(HWND hwnd_static, HBITMAP* storage, HBITMAP new_bmp);

#endif
