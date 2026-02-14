#ifndef AABB_CUH
#define AABB_CUH

#include "vec3.cuh"
#include "ray.cuh"
#include "interval.cuh"
#include <algorithm>

class aabb {
public:
    interval x, y, z;

    __host__ __device__ aabb() {}

    __host__ __device__ aabb(const interval& x, const interval& y, const interval& z)
        : x(x), y(y), z(z) {}

    __host__ __device__ aabb(const point3& a, const point3& b) {
        x = (a[0] <= b[0]) ? interval(a[0], b[0]) : interval(b[0], a[0]);
        y = (a[1] <= b[1]) ? interval(a[1], b[1]) : interval(b[1], a[1]);
        z = (a[2] <= b[2]) ? interval(a[2], b[2]) : interval(b[2], a[2]);
        
        pad_to_minimums();
    }

    __host__ __device__ aabb(const aabb& box0, const aabb& box1) {
        x = interval(box0.x, box1.x);
        y = interval(box0.y, box1.y);
        z = interval(box0.z, box1.z);
    }

    __host__ __device__ const interval& axis_interval(int n) const {
        if (n == 1) return y;
        if (n == 2) return z;
        return x;
    }

    __device__ bool hit(const ray& r, interval ray_t) const {
        const point3& ray_orig = r.origin();
        const vec3& ray_dir = r.direction();

        for (int axis = 0; axis < 3; axis++) {
            const interval& ax = axis_interval(axis);
            const float adinv = 1.0f / ray_dir[axis];

            auto t0 = (ax.min - ray_orig[axis]) * adinv;
            auto t1 = (ax.max - ray_orig[axis]) * adinv;

            if (t0 > t1) {
                auto temp = t0;
                t0 = t1;
                t1 = temp;
            }

            if (t0 > ray_t.min) ray_t.min = t0;
            if (t1 < ray_t.max) ray_t.max = t1;

            if (ray_t.max <= ray_t.min)
                return false;
        }
        return true;
    }
    
    __device__ bool hit_optimized(const vec3& inv_dir, const vec3& origin_mul_inv, 
                                  float tmin, float tmax) const {
        float tx0 = fmaf(inv_dir.x(), x.min, origin_mul_inv.x());
        float tx1 = fmaf(inv_dir.x(), x.max, origin_mul_inv.x());
        float ty0 = fmaf(inv_dir.y(), y.min, origin_mul_inv.y());
        float ty1 = fmaf(inv_dir.y(), y.max, origin_mul_inv.y());
        float tz0 = fmaf(inv_dir.z(), z.min, origin_mul_inv.z());
        float tz1 = fmaf(inv_dir.z(), z.max, origin_mul_inv.z());
        
        float tEnter = fmaxf(fmaxf(fminf(tx0, tx1), fminf(ty0, ty1)),
                             fmaxf(fminf(tz0, tz1), tmin));
        float tExit = fminf(fminf(fmaxf(tx0, tx1), fmaxf(ty0, ty1)),
                            fminf(fmaxf(tz0, tz1), tmax));
        
        return tEnter <= tExit;
    }
    
    __device__ float hit_distance(const ray& r, const vec3& inv_dir) const {
        const point3& ray_orig = r.origin();
        
        float tmin = 0.0f;
        float tmax = 1e30f;
        
        for (int axis = 0; axis < 3; axis++) {
            const interval& ax = axis_interval(axis);
            float t0 = (ax.min - ray_orig[axis]) * inv_dir[axis];
            float t1 = (ax.max - ray_orig[axis]) * inv_dir[axis];
            
            if (inv_dir[axis] < 0.0f) {
                float temp = t0;
                t0 = t1;
                t1 = temp;
            }
            
            tmin = fmaxf(tmin, t0);
            tmax = fminf(tmax, t1);
        }
        
        return (tmax >= tmin) ? tmin : 1e30f;
    }

    __host__ __device__ float surface_area() const {
        float dx = x.size();
        float dy = y.size();
        float dz = z.size();
        return 2.0f * (dx * dy + dy * dz + dz * dx);
    }

    __host__ __device__ point3 center() const {
        return point3(x.min + x.size() * 0.5,
                      y.min + y.size() * 0.5,
                      z.min + z.size() * 0.5);
    }

    __host__ __device__ int longest_axis() const {
        if (x.size() > y.size())
            return x.size() > z.size() ? 0 : 2;
        else
            return y.size() > z.size() ? 1 : 2;
    }

private:
    __host__ __device__ void pad_to_minimums() {
        float delta = 0.0001f;
        if (x.size() < delta) x = x.expand(delta);
        if (y.size() < delta) y = y.expand(delta);
        if (z.size() < delta) z = z.expand(delta);
    }
};

#endif
