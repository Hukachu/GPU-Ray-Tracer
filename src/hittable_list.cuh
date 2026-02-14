#ifndef HITTABLE_LIST_CUH
#define HITTABLE_LIST_CUH

#include "hittable.cuh"
#include "ray.cuh"
#include "interval.cuh"
#include "sphere.cuh"
#include "triangle.cuh"

__device__ inline bool world_hit(const sphere* spheres, int num_spheres, 
                                  const ray& r, interval ray_t, HitRecord& rec) {
    HitRecord temp_rec;
    bool hit_anything = false;
    auto closest_so_far = ray_t.max;

    for (int i = 0; i < num_spheres; i++) {
        if (spheres[i].hit(r, interval(ray_t.min, closest_so_far), temp_rec)) {
            hit_anything = true;
            closest_so_far = temp_rec.t;
            rec = temp_rec;
        }
    }

    return hit_anything;
}

__device__ inline bool world_hit_with_triangles(
    const sphere* spheres, int num_spheres,
    const triangle* triangles, int num_triangles,
    const ray& r, interval ray_t, HitRecord& rec) {
    
    HitRecord temp_rec;
    bool hit_anything = false;
    auto closest_so_far = ray_t.max;

    for (int i = 0; i < num_spheres; i++) {
        if (spheres[i].hit(r, interval(ray_t.min, closest_so_far), temp_rec)) {
            hit_anything = true;
            closest_so_far = temp_rec.t;
            rec = temp_rec;
        }
    }
    
    for (int i = 0; i < num_triangles; i++) {
        if (triangles[i].hit(r, interval(ray_t.min, closest_so_far), temp_rec)) {
            hit_anything = true;
            closest_so_far = temp_rec.t;
            rec = temp_rec;
        }
    }
    
    return hit_anything;
}

#endif
