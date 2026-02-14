#ifndef RTWEEKEND_CUH
#define RTWEEKEND_CUH

#include <cuda_runtime.h>
#include <cstdlib>

constexpr float infinity = 1e38f;
constexpr float pi = 3.1415926535897932385f;

__host__ __device__ inline float degrees_to_radians(float degrees) {
    return degrees * pi / 180.0f;
}

inline float random_double(float min = 0.0f, float max = 1.0f) {
    return min + (max - min) * rand() / (RAND_MAX + 1.0f);
}

#include "color.cuh"
#include "interval.cuh"
#include "ray.cuh"
#include "vec3.cuh"

#endif
