#ifndef SPHERE_CUH
#define SPHERE_CUH

#include "hittable.cuh"
#include "vec3.cuh"
#include "ray.cuh"
#include "interval.cuh"
#include "rtweekend.cuh"

class sphere {
  public:
    ray center;
    float radius;
    int mat_idx;

    __host__ __device__ sphere() {}
    
    __host__ __device__ sphere(const point3& static_center, float r, int m)
      : center(static_center, vec3(0,0,0)), radius(fmaxf(0.0f, r)), mat_idx(m) {}

    __host__ __device__ sphere(const point3& center1, const point3& center2, float r, int m)
      : center(center1, center2 - center1), radius(fmaxf(0.0f, r)), mat_idx(m) {}

    __device__ bool hit(const ray& r, interval ray_t, HitRecord& rec) const {
        point3 current_center = center.at(r.time());
        vec3 oc = current_center - r.origin();
        auto a = r.direction().length_squared();
        auto h = dot(r.direction(), oc);
        auto c = oc.length_squared() - radius*radius;

        auto discriminant = h*h - a*c;
        if (discriminant < 0)
            return false;

        auto sqrtd = sqrtf(discriminant);
        
        auto root = (h - sqrtd) / a;
        if (!ray_t.surrounds(root)) {
            root = (h + sqrtd) / a;
            if (!ray_t.surrounds(root))
                return false;
        }

        rec.t = root;
        rec.p = r.at(rec.t);
        vec3 outward_normal = (rec.p - current_center) / radius;
        rec.set_face_normal(r, outward_normal);
        get_sphere_uv(outward_normal, rec.u, rec.v);
        rec.mat_idx = mat_idx;

        return true;
    }

  private:
    __device__ static void get_sphere_uv(const point3& p, float& u, float& v) {
        auto theta = acosf(-p.y());
        auto phi = atan2f(-p.z(), p.x()) + pi;

        u = phi / (2*pi);
        v = theta / pi;
    }
};

#endif
