#ifndef BVH_CUH
#define BVH_CUH

#include "aabb.cuh"
#include "triangle.cuh"
#include "hittable.cuh"
#include <algorithm>
#include <vector>

struct BVHNode {
    aabb bounds;
    int left;
    int right;
    
    __host__ __device__ BVHNode() : left(-1), right(-1) {}
    
    __host__ __device__ bool is_leaf() const {
        return right == -1;
    }
};

class BVH {
public:
    std::vector<BVHNode> nodes;
    int root_index;
    std::vector<aabb> triangle_bounds;

    BVH() : root_index(-1) {}

    void build(triangle* triangles, int num_triangles) {
        if (num_triangles == 0) return;

        nodes.reserve(2 * num_triangles - 1);

        triangle_bounds.resize(num_triangles);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < num_triangles; i++) {
            triangle_bounds[i] = triangles[i].bounding_box();
        }

        std::vector<int> indices(num_triangles);
        #pragma omp parallel for schedule(static)
        for (int i = 0; i < num_triangles; i++) {
            indices[i] = i;
        }

        root_index = build_recursive(triangles, indices.data(), 0, num_triangles, 0);
    }

private:
    int build_recursive(triangle* triangles, int* indices, int start, int end, int depth) {
        int span = end - start;

        aabb bbox = triangle_bounds[indices[start]];
        for (int i = start + 1; i < end; i++) {
            bbox = aabb(bbox, triangle_bounds[indices[i]]);
        }

        if (span == 1) {
            BVHNode leaf;
            leaf.bounds = bbox;
            leaf.left = indices[start];
            leaf.right = -1;
            nodes.push_back(leaf);
            return nodes.size() - 1;
        }

        if (span == 2) {
            BVHNode leaf1;
            leaf1.bounds = triangle_bounds[indices[start]];
            leaf1.left = indices[start];
            leaf1.right = -1;
            nodes.push_back(leaf1);
            int left_idx = nodes.size() - 1;

            BVHNode leaf2;
            leaf2.bounds = triangle_bounds[indices[start + 1]];
            leaf2.left = indices[start + 1];
            leaf2.right = -1;
            nodes.push_back(leaf2);
            int right_idx = nodes.size() - 1;

            BVHNode internal;
            internal.bounds = aabb(leaf1.bounds, leaf2.bounds);
            internal.left = left_idx;
            internal.right = right_idx;
            nodes.push_back(internal);
            return nodes.size() - 1;
        }

        int best_axis = 0;
        int best_split = start + span / 2;
        float best_cost = 1e30f;

        const float traversal_cost = 0.3f;
        const float intersection_cost = 1.0f;
        float parent_sa = bbox.surface_area();

        const int num_bins = (span > 128) ? 16 : (span > 32 ? 8 : span / 2);
        
        for (int axis = 0; axis < 3; axis++) {
            std::sort(indices + start, indices + end, 
                [&](int a, int b) {
                    return triangle_bounds[a].center()[axis] < 
                           triangle_bounds[b].center()[axis];
                });

            for (int bin = 1; bin < num_bins; bin++) {
                int split_pos = start + (span * bin) / num_bins;
                
                aabb left_box = triangle_bounds[indices[start]];
                for (int i = start + 1; i < split_pos; i++) {
                    left_box = aabb(left_box, triangle_bounds[indices[i]]);
                }
                
                aabb right_box = triangle_bounds[indices[split_pos]];
                for (int i = split_pos + 1; i < end; i++) {
                    right_box = aabb(right_box, triangle_bounds[indices[i]]);
                }
                
                float left_count = split_pos - start;
                float right_count = end - split_pos;
                float left_sa = left_box.surface_area();
                float right_sa = right_box.surface_area();

                float cost = traversal_cost + 
                              (left_count * left_sa + right_count * right_sa) / 
                              parent_sa * intersection_cost;

                if (cost < best_cost) {
                    best_cost = cost;
                    best_axis = axis;
                    best_split = split_pos;
                }
            }
        }

        if (best_axis != 2) {
            std::sort(indices + start, indices + end,
                [&](int a, int b) {
                    return triangle_bounds[a].center()[best_axis] < 
                           triangle_bounds[b].center()[best_axis];
                });
        }

        int left_idx = build_recursive(triangles, indices, start, best_split, depth + 1);
        int right_idx = build_recursive(triangles, indices, best_split, end, depth + 1);

        BVHNode internal;
        internal.bounds = aabb(nodes[left_idx].bounds, nodes[right_idx].bounds);
        internal.left = left_idx;
        internal.right = right_idx;
        nodes.push_back(internal);

        return nodes.size() - 1;
    }
};

__device__ inline bool bvh_hit(const BVHNode* nodes, int root_idx,
                               const triangle* triangles,
                               const ray& r, interval ray_t,
                               HitRecord& rec) {
    if (root_idx < 0) return false;

    int stack[32];
    int stack_ptr = 0;
    
    bool hit_anything = false;
    float closest_so_far = ray_t.max;
    int node_idx = root_idx;

    const vec3 inv_dir = vec3(1.0f / r.direction().x(), 
                              1.0f / r.direction().y(), 
                              1.0f / r.direction().z());
    const vec3 origin_mul_inv = vec3(-r.origin().x() * inv_dir.x(),
                                     -r.origin().y() * inv_dir.y(),
                                     -r.origin().z() * inv_dir.z());

    while (true) {
        const BVHNode& node = nodes[node_idx];

        if (node.bounds.hit_optimized(inv_dir, origin_mul_inv, ray_t.min, closest_so_far)) {
            if (node.is_leaf()) {
                HitRecord temp_rec;
                if (triangles[node.left].hit(r, interval(ray_t.min, closest_so_far), temp_rec)) {
                    hit_anything = true;
                    closest_so_far = temp_rec.t;
                    rec = temp_rec;
                }
                
                if (stack_ptr == 0) break;
                node_idx = stack[--stack_ptr];
            }
            else {
                int left_idx = node.left;
                int right_idx = node.right;
                
                float dist_left = nodes[left_idx].bounds.hit_distance(r, inv_dir);
                float dist_right = nodes[right_idx].bounds.hit_distance(r, inv_dir);
                
                if (dist_left < dist_right) {
                    if (dist_right < closest_so_far) stack[stack_ptr++] = right_idx;
                    if (dist_left < closest_so_far) node_idx = left_idx;
                    else if (stack_ptr > 0) node_idx = stack[--stack_ptr];
                    else break;
                } else {
                    if (dist_left < closest_so_far) stack[stack_ptr++] = left_idx;
                    if (dist_right < closest_so_far) node_idx = right_idx;
                    else if (stack_ptr > 0) node_idx = stack[--stack_ptr];
                    else break;
                }
            }
        } else {
            if (stack_ptr == 0) break;
            node_idx = stack[--stack_ptr];
        }
    }

    return hit_anything;
}

#endif
