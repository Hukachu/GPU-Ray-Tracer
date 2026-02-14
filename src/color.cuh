#ifndef COLOR_CUH
#define COLOR_CUH

#include "interval.cuh"
#include "vec3.cuh"

using color = vec3;

__device__ inline double linear_to_gamma(double linear_component) {
    if (linear_component > 0)
        return sqrt(linear_component);

    return 0;
}

__device__ inline double gamma_to_linear(double gamma_component) {
    return gamma_component * gamma_component;
}


__device__ inline void write_color_bgra(unsigned char* buffer, int byte_offset, const color& pixel_color) {
    auto r = pixel_color.x();
    auto g = pixel_color.y();
    auto b = pixel_color.z();

    r = linear_to_gamma(r);
    g = linear_to_gamma(g);
    b = linear_to_gamma(b);

    const interval intensity(0.000, 0.999);
    int rbyte = int(256 * intensity.clamp(r));
    int gbyte = int(256 * intensity.clamp(g));
    int bbyte = int(256 * intensity.clamp(b));

    buffer[byte_offset + 0] = bbyte;
    buffer[byte_offset + 1] = gbyte;
    buffer[byte_offset + 2] = rbyte;
    buffer[byte_offset + 3] = 255; 
}

#endif
