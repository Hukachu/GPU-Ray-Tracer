# CUDA Ray Tracer

GPU-accelerated interactive ray tracer with BVH acceleration structure for real-time rendering of complex triangle meshes.

## Features

- **CUDA-accelerated rendering** - Progressive path tracing on GPU
- **BVH acceleration** - SAH-based construction for fast ray-triangle intersection
- **Interactive camera** - WASD movement and mouse look controls
- **Progressive rendering** - Accumulates samples for noise reduction when static
- **OBJ model loading** - Supports multiple models with different materials
- **Material types** - Lambertian, metal, and dielectric (glass) materials

## Requirements

- **CUDA Toolkit** (11.0+)
- **CMake** (3.20+)
- **⚠️ SFML 2.6.1** - **REQUIRED for interactive window**
  - **Download:** [https://www.sfml-dev.org/download/sfml/2.6.1/](https://www.sfml-dev.org/download/sfml/2.6.1/)
  - Download the .zip file and extract the contents to C:/ (eg. C:/SFML-2.6.1)
- **C++17 compiler** with CUDA support
- **NVIDIA GPU** with compute capability 6.0+

## Build

```powershell
mkdir build
cd build
cmake ..
cmake --build . --config Release
```

## Run

### Interactive Mode
```powershell
cd build\Release
.\RayTracingInteractive.exe
```

**Controls:**
- Click window to capture mouse
- `W/A/S/D` - Move forward/left/back/right
- `Q/E` - Move down/up
- Mouse - Look around
- `ESC` - Release mouse


## Models

Place `.obj` files in the `models/` directory. The CMake build automatically copies this folder to the output directory.

Example models loaded by default:
- Stand, TV, Table, Sofa, Shelf, Decoration, Carpet, Floor, Lamp, ShelfDeco
