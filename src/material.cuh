#ifndef MATERIAL_CUH
#define MATERIAL_CUH

#include "hittable.cuh"
#include "vec3.cuh"
#include "ray.cuh"
#include <curand_kernel.h>

enum MaterialType {
    LAMBERTIAN = 0,
    METAL = 1,
    DIELECTRIC = 2
};

struct Material {
    MaterialType type;
    vec3 albedo;
    float fuzz;
    float ref_idx; 

    __host__ __device__ Material() {}

    __host__ __device__ Material(MaterialType t, vec3 a, float f = 0.0f, float ri = 1.0f)
        : type(t), albedo(a), fuzz(f), ref_idx(ri) {}
};

__device__ inline vec3 random_unit_vector(curandState* rand_state) {
    while (true) {
        auto p = 2.0f * vec3(curand_uniform(rand_state),
                            curand_uniform(rand_state),
                            curand_uniform(rand_state)) - vec3(1, 1, 1);
        auto lensq = p.length_squared();
        if (1e-10f < lensq && lensq <= 1.0f)
            return p / sqrtf(lensq);
    }
}

__device__ inline float reflectance(float cosine, float ref_idx) {
    auto r0 = (1.0f - ref_idx) / (1.0f + ref_idx);
    r0 = r0 * r0;
    return r0 + (1.0f - r0) * powf((1.0f - cosine), 5.0f);
}

__device__ inline bool scatter(const Material& mat, const ray& r_in, const HitRecord& rec,
                                vec3& attenuation, ray& scattered, curandState* rand_state) {
    
    if (mat.type == LAMBERTIAN) {
        auto scatter_direction = rec.normal + random_unit_vector(rand_state);

        if (scatter_direction.near_zero())
            scatter_direction = rec.normal;

        scattered = ray(rec.p, scatter_direction, r_in.time());
        attenuation = mat.albedo;
        return true;
    }
    else if (mat.type == METAL) {
        vec3 reflected = reflect(r_in.direction(), rec.normal);
        reflected = unit_vector(reflected) + (mat.fuzz * random_unit_vector(rand_state));
        scattered = ray(rec.p, reflected, r_in.time());
        attenuation = mat.albedo;
        return (dot(scattered.direction(), rec.normal) > 0);
    }
    else if (mat.type == DIELECTRIC) {
        attenuation = vec3(1.0f, 1.0f, 1.0f);
        float ri = rec.front_face ? (1.0f / mat.ref_idx) : mat.ref_idx;

        vec3 unit_direction = unit_vector(r_in.direction());
        float cos_theta = fminf(dot(-unit_direction, rec.normal), 1.0f);
        float sin_theta = sqrtf(1.0f - cos_theta * cos_theta);

        bool cannot_refract = ri * sin_theta > 1.0f;
        vec3 direction;

        if (cannot_refract || reflectance(cos_theta, ri) > curand_uniform(rand_state))
            direction = reflect(unit_direction, rec.normal);
        else
            direction = refract(unit_direction, rec.normal, ri);

        scattered = ray(rec.p, direction, r_in.time());
        return true;
    }
    
    return false;
}

#endif
