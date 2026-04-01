# Optional local dependencies

This folder is **intentionally not committed** to git (see `.gitignore`). Populate it on each machine if you want CMake to auto-detect OpenCV and ONNX Runtime without `-DOpenCV_DIR` / `-DONNXRUNTIME_ROOT`.

## Layout (any one of these works)

**OpenCV** — place or build so that **one** of these paths contains `OpenCVConfig.cmake`:

- `opencv/install/x64/vc17/lib` (Windows MSVC)
- `opencv/install/x64/vc16/lib`
- `opencv/build/x64/vc17/lib`
- `opencv/install` (generic)

**ONNX Runtime** — unzip a release from [ONNX Runtime releases](https://github.com/microsoft/onnxruntime/releases) so the folder name matches `onnxruntime-*`, for example:

- Windows: `onnxruntime-win-x64-1.22.0/` with `include/`, `lib/onnxruntime.lib`, `lib/onnxruntime.dll`
- Linux: `onnxruntime-linux-x64-1.22.0/` with `include/`, `lib/libonnxruntime.so`
- macOS: `onnxruntime-osx-arm64-1.22.0/` (or x64) with `include/`, `lib/libonnxruntime.dylib`

CMake scans `LIBS/onnxruntime-*` and picks the first tree that has the expected headers and library.

## Without this folder

Install OpenCV and ONNX Runtime anywhere on the system and configure CMake explicitly, for example:

```bash
cmake -B build -S . \
  -DOpenCV_DIR=/path/to/opencv/lib/cmake/opencv4 \
  -DONNXRUNTIME_ROOT=/path/to/onnxruntime
```

See the project `README.md` for full instructions.
