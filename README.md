# glue_yolo_onnx_cli

Small **C++17** CLI for **Ultralytics YOLO** ONNX models using **OpenCV** and **ONNX Runtime**. Matches GLUE’s Python stages `YoloOnnxStage` (detection) and `YoloSegOnnxStage` (segmentation).

- **Windows**: double-click `yolo_onnx_cli.exe` (no arguments) for a **single small window**: pick **model**, **image**, optional **class names** file, **output folder**, choose **detection / segmentation**, set **thresholds**, then **Run**. You get **input preview**, **annotated result preview**, the **JSON path**, and **Open output folder**. Command-line mode is unchanged when you pass `--model` / `--image` / etc.
- **Linux / macOS**: command line only (no interactive UI).

## Requirements

- **CMake** 3.16+
- **Compiler** with C++17 (MSVC, GCC, Clang)
- **OpenCV** with modules: `core`, `imgproc`, `imgcodecs`
- **ONNX Runtime** C++ package

## Quick build (after dependencies are installed)

Configure and build from **this directory** (paths are always relative to the repo root—safe to move or clone anywhere):

```bash
cmake -B build -S .
cmake --build build --config Release   # MSVC
# or: cmake --build build             # Ninja / Unix Makefiles
```

**Windows helper:** `build.ps1` or `build.bat` (same as the commands above; `build.bat` pauses at the end).

### Pointing CMake at OpenCV and ONNX Runtime

If you do **not** use the optional `LIBS/` layout (see `LIBS/README.md`), set:

| Variable | Meaning |
|----------|---------|
| `OpenCV_DIR` | Directory containing `OpenCVConfig.cmake` (often `.../lib/cmake/opencv4` or `.../x64/vc17/lib`) |
| `ONNXRUNTIME_ROOT` | Root folder with `include/` and `lib/` (`onnxruntime.lib` / `libonnxruntime.so` / `libonnxruntime.dylib`) |

Examples:

```bash
# Windows (cmd)
set ONNXRUNTIME_ROOT=C:\dev\onnxruntime-win-x64-1.22.0
set OpenCV_DIR=C:\opencv\build\x64\vc17\lib
cmake -B build -S . -DONNXRUNTIME_ROOT=%ONNXRUNTIME_ROOT% -DOpenCV_DIR=%OpenCV_DIR%

# Linux / macOS
cmake -B build -S . \
  -DONNXRUNTIME_ROOT=$HOME/opt/onnxruntime \
  -DOpenCV_DIR=/usr/lib/x86_64-linux-gnu/cmake/opencv4
```

If CMake cached a wrong path from an old machine, delete the whole `build/` directory or run `cmake -U OpenCV_DIR -U ONNXRUNTIME_ROOT -B build -S .`. On Windows, `build.ps1` detects when `build/` came from another folder path and removes it before configuring.

## Run

**Thresholds and limits (terminal)** — same defaults as GLUE Python stages:

| Flag | Default | Meaning |
|------|---------|---------|
| `--conf` | `0.25` | Minimum class confidence |
| `--iou` | `0.45` | IoU threshold for NMS |
| `--input-size` | `640` | Letterbox edge length |
| `--max-det` | `300` | Cap on boxes after NMS |
| `--mask-threshold` | `0.5` | Segmentation: mask binarization |

Example (stricter confidence, smaller max count):

```bash
yolo_onnx_cli.exe --model yolo11n.onnx --image photo.jpg --conf 0.4 --iou 0.5 --max-det 100 --json
```

**Detection** (single 3D output, standard YOLO ONNX export):

```bash
./build/Release/yolo_onnx_cli.exe --model yolo11n.onnx --image photo.jpg --classes coco80.txt --json --out-image out.jpg
```

**Segmentation** (predictions + mask protos):

```bash
./build/Release/yolo_onnx_cli.exe --model yolo11n-seg.onnx --image photo.jpg --mode segmentation --classes coco80.txt --json --out-image out.jpg
```

Use `--help` for all flags (`--mode`, `--mask-threshold`, `--interactive` / `-i` on Windows, etc.).

## Using as a library (C++)

The build produces a static library target **`glue_yolo_onnx`** (alias **`glue_yolo_onnx::glue_yolo_onnx`**) you can link from your own CMake project. Public headers live under `src/`:

| Header | Purpose |
|--------|---------|
| `yolo_onnx.hpp` | `run_yolo_onnx`, `run_yolo_seg_onnx`, result structs, `YoloOptions` |
| `glue_yolo_run.hpp` | Optional `run_pipeline` (CLI-style I/O), **`format_yolo_result_json`**, **`format_yolo_seg_result_json`**, **`load_class_names_file`** |

JSON output uses a stable `schema` field: **`glue_yolo_onnx/1`** (same shape as the CLI `--json` flag), so scripts and services can rely on it.

**add_subdirectory** (vendored copy of this repo):

```cmake
set(GLUE_YOLO_BUILD_CLI OFF CACHE BOOL "")   # optional: skip the CLI
add_subdirectory(third_party/glue_yolo_onnx)
target_link_libraries(my_app PRIVATE glue_yolo_onnx::glue_yolo_onnx)
# Include path for glue_yolo headers is propagated by the target; use #include "yolo_onnx.hpp"
```

**FetchContent** (Git tag or branch instead of a path):

```cmake
include(FetchContent)
FetchContent_Declare(glue_yolo_onnx
  GIT_REPOSITORY https://github.com/YOUR_ORG/glue_yolo_onnx.git
  GIT_TAG        main)
set(GLUE_YOLO_BUILD_CLI OFF CACHE BOOL "")
FetchContent_MakeAvailable(glue_yolo_onnx)
target_link_libraries(my_app PRIVATE glue_yolo_onnx::glue_yolo_onnx)
```

You still need **OpenCV** and **ONNX Runtime** discoverable the same way as for a normal build (`OpenCV_DIR`, `ONNXRUNTIME_ROOT`, or a `LIBS/` layout). Enable **`GLUE_YOLO_BUILD_EXAMPLES=ON`** to build `examples/minimal_detect.cpp`.

## License

Released under the [MIT License](LICENSE).

## Standalone GitHub repository

This directory is **self-contained**: you can copy `cpp_yolo_onnx` anywhere, run `git init` in it, and publish it as its own repo. Nothing in the build assumes a parent “GLUE” tree or fixed drive letters—only **CMake** variables and optional **`LIBS/`** (untracked) matter.

**CI:** [`.github/workflows/ci.yml`](.github/workflows/ci.yml) builds on **Ubuntu** (OpenCV from `apt`, ONNX Runtime downloaded from the official release). Triggers on pushes and pull requests to `main` or `master`; rename your default branch or edit the `on:` section if you use something else.

## Repository layout

| Path | Purpose |
|------|---------|
| `src/` | Library + CLI sources; public headers for embedding |
| `examples/` | Optional minimal CMake example (`GLUE_YOLO_BUILD_EXAMPLES`) |
| `CMakeLists.txt` | Build — uses only `CMAKE_CURRENT_SOURCE_DIR` |
| `build/` | Local build directory — **gitignored**; recreate after clone |
| `LIBS/` | **Optional** local OpenCV / ONNX Runtime trees — contents **gitignored**; see `LIBS/README.md` |
| `.github/workflows/` | GitHub Actions CI (Linux build) |

## Windows notes

- The build tries to copy `onnxruntime.dll` and OpenCV `opencv_*.dll` next to `yolo_onnx_cli.exe` when they are found via CMake imported targets (disable with **`GLUE_YOLO_COPY_RUNTIME_DLLS=OFF`** if you link those libraries statically instead).
- **Single EXE with no extra DLLs:** standard prebuilt OpenCV and ONNX Runtime are usually shared libraries. Getting a truly standalone `.exe` means **statically linking** ONNX Runtime and OpenCV (and often the MSVC runtime via `/MT`). That is an advanced build; the default is a small set of DLLs next to the exe.
- If linking fails because `yolo_onnx_cli.exe` is locked, close a running copy of the exe and rebuild.

## More detail

See `BUILD.txt` for additional Windows-focused notes and troubleshooting.
