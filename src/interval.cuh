#ifndef INTERVAL_CUH
#define INTERVAL_CUH

#include <cuda_runtime.h>

class interval {
  public:
    float min, max;

    __host__ __device__ interval() : min(+1e38f), max(-1e38f) {} 

    __host__ __device__ interval(float min, float max) : min(min), max(max) {}

    __host__ __device__ interval(const interval& a, const interval& b) {
        min = a.min <= b.min ? a.min : b.min;
        max = a.max >= b.max ? a.max : b.max;
    }

    __host__ __device__ float size() const {
        return max - min;
    }

    __host__ __device__ interval expand(float delta) const {
        auto padding = delta / 2;
        return interval(min - padding, max + padding);
    }

    __host__ __device__ bool contains(float x) const {
        return min <= x && x <= max;
    }

    __host__ __device__ bool surrounds(float x) const {
        return min < x && x < max;
    }

    __host__ __device__ float clamp(float x) const {
        if (x < min) return min;
        if (x > max) return max;
        return x;
    }

    static const interval empty, universe;
};

#endif
