#pragma once

#ifdef _WIN32

/// Single lightweight desktop window (Win32): choose model, image, optional labels, output folder,
/// detection vs segmentation, thresholds, then Run — input preview, result preview, JSON path, open folder.
/// No separate console output in this mode (console is detached).
/// @return process exit code (0 ok)
int run_windows_interactive_mode(const char* argv0);

#endif
