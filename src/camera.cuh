#ifndef CAMERA_CUH
#define CAMERA_CUH

#include "vec3.cuh"
#include "ray.cuh"
#include "rtweekend.cuh"
#include <curand_kernel.h>

class camera {
public:
    float aspect_ratio = 1.0f;
    int image_width = 100;
    int samples_per_pixel = 10;
    int max_depth = 10;

    float vfov = 90.0f;
    point3 lookfrom = point3(0, 0, 0);
    point3 lookat = point3(0, 0, -1);
    vec3 vup = vec3(0, 1, 0);

    float defocus_angle = 0.0f;
    float focus_dist = 10.0f;

    int image_height;
    point3 center;
    point3 pixel00_loc;
    vec3 pixel_delta_u;
    vec3 pixel_delta_v;
    vec3 u, v, w;
    vec3 defocus_disk_u;
    vec3 defocus_disk_v;

    __host__ void initialize() {
        image_height = int(image_width / aspect_ratio);
        image_height = (image_height < 1) ? 1 : image_height;

        center = lookfrom;

        auto theta = degrees_to_radians(vfov);
        auto h = tanf(theta / 2.0f);
        auto viewport_height = 2.0f * h * focus_dist;
        auto viewport_width = viewport_height * (float(image_width) / image_height);

        w = unit_vector(lookfrom - lookat);
        u = unit_vector(cross(vup, w));
        v = cross(w, u);

        vec3 viewport_u = viewport_width * u;
        vec3 viewport_v = viewport_height * -v;

        pixel_delta_u = viewport_u / image_width;
        pixel_delta_v = viewport_v / image_height;

        auto viewport_upper_left = center - (focus_dist * w) - viewport_u / 2.0f - viewport_v / 2.0f;
        pixel00_loc = viewport_upper_left + 0.5f * (pixel_delta_u + pixel_delta_v);

        auto defocus_radius = focus_dist * tanf(degrees_to_radians(defocus_angle / 2.0f));
        defocus_disk_u = u * defocus_radius;
        defocus_disk_v = v * defocus_radius;
    }

    __device__ ray get_ray(int i, int j, curandState* rand_state) const {
        auto offset = sample_square(rand_state);
        auto pixel_sample = pixel00_loc
                          + ((i + offset.x()) * pixel_delta_u)
                          + ((j + offset.y()) * pixel_delta_v);

        auto ray_origin = (defocus_angle <= 0) ? center : defocus_disk_sample(rand_state);
        auto ray_direction = pixel_sample - ray_origin;
        auto ray_time = curand_uniform(rand_state);

        return ray(ray_origin, ray_direction, ray_time);
    }

private:
    __device__ vec3 sample_square(curandState* rand_state) const {
        return vec3(curand_uniform(rand_state) - 0.5f, 
                   curand_uniform(rand_state) - 0.5f, 
                   0);
    }

    __device__ point3 defocus_disk_sample(curandState* rand_state) const {
        auto p = random_in_unit_disk(rand_state);
        return center + (p[0] * defocus_disk_u) + (p[1] * defocus_disk_v);
    }
    __device__ vec3 random_in_unit_disk(curandState* rand_state) const {
        while (true) {
            auto p = vec3(2.0f * curand_uniform(rand_state) - 1.0f,
                         2.0f * curand_uniform(rand_state) - 1.0f,
                         0);
            if (p.length_squared() < 1)
                return p;
        }
    }
};

#endif
