#ifndef HITTABLE_CUH
#define HITTABLE_CUH

#include "vec3.cuh"
#include "ray.cuh"

struct HitRecord {
    point3 p;
    vec3 normal;
    float t;
    float u;
    float v;
    bool front_face;
    int mat_idx;

    __device__ void set_face_normal(const ray& r, const vec3& outward_normal) {
        front_face = dot(r.direction(), outward_normal) < 0;
        normal = front_face ? outward_normal : -outward_normal;
    }
};

#endif
