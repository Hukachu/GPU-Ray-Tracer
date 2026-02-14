#ifndef TRIANGLE_CUH
#define TRIANGLE_CUH

#include "hittable.cuh"
#include "vec3.cuh"
#include "ray.cuh"
#include "interval.cuh"
#include "rtweekend.cuh"
#include "aabb.cuh"

class triangle{
    public:
        point3 v0, v1, v2;
        int mat_idx;
        vec3 normal;

        __host__ __device__ triangle() {}

        __host__ __device__ triangle(const point3& a, const point3& b, const point3& c, int m)
            : v0(a), v1(b), v2(c), mat_idx(m) {
                normal = unit_vector(cross(v1 - v0, v2 - v0));
            }
        
        __device__ bool hit(const ray& r, interval ray_t, HitRecord& rec) const {
            const float EPSILON = 1e-8f;
            vec3 edge1 = v1 - v0;
            vec3 edge2 = v2 - v0;
            vec3 h = cross(r.direction(), edge2);
            float a = dot(edge1, h);

            if (fabsf(a) < EPSILON)
                return false;

            float f = 1.0f / a;
            vec3 s = r.origin() - v0;
            float u = f * dot(s, h);

            if (u < 0.0f || u > 1.0f)
                return false;

            vec3 q = cross(s, edge1);
            float v = f * dot(r.direction(), q);

            if (v < 0.0f || u + v > 1.0f)
                return false;

            float t = f * dot(edge2, q);

            if (!ray_t.surrounds(t))
                return false;

            rec.t = t;
            rec.p = r.at(rec.t);
            rec.set_face_normal(r, normal);
            rec.u = u;
            rec.v = v;
            rec.mat_idx = mat_idx;

            return true;
        }

        __host__ aabb bounding_box() const;
};

inline __host__ aabb triangle::bounding_box() const {
    point3 min_corner(
        fminf(fminf(v0.x(), v1.x()), v2.x()),
        fminf(fminf(v0.y(), v1.y()), v2.y()),
        fminf(fminf(v0.z(), v1.z()), v2.z())
    );
    
    point3 max_corner(
        fmaxf(fmaxf(v0.x(), v1.x()), v2.x()),
        fmaxf(fmaxf(v0.y(), v1.y()), v2.y()),
        fmaxf(fmaxf(v0.z(), v1.z()), v2.z())
    );
    
    return aabb(min_corner, max_corner);
}

#endif