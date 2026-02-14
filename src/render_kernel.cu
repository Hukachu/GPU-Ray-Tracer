#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <stdio.h>

#include "camera.cuh"
#include "sphere.cuh"
#include "triangle.cuh"
#include "material.cuh"
#include "hittable_list.cuh"
#include "color.cuh"
#include "rtweekend.cuh"
#include "bvh.cuh"

struct RenderParams {
    sphere* spheres;
    BVHNode* bvh_nodes;
    triangle* triangles;
    Material* materials;
    
    float camera_center[3];
    float pixel00_loc[3];
    float pixel_delta_u[3];
    float pixel_delta_v[3];
    float camera_u[3];
    float camera_v[3];
    float camera_w[3];
    float defocus_disk_u[3];
    float defocus_disk_v[3];
    float defocus_angle;
    
    int image_width;
    int image_height;
    int num_spheres;
    int num_triangles;
    int bvh_root;
    int max_depth;
};

__constant__ RenderParams d_params;

__global__ void init_curand_states(curandState* states, int width, int height, unsigned long long seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (i >= width || j >= height) return;
    
    int pixel_idx = j * width + i;
    curand_init(seed + pixel_idx, 0, 0, &states[pixel_idx]);
}

__device__ color ray_color(const ray& r, int depth, curandState* rand_state) {
    ray cur_ray = r;
    color cur_attenuation(1.0f, 1.0f, 1.0f);
    
    for (int d = 0; d < depth; d++) {
        if (d >= 1) {
            float continuation_prob = fminf(0.9f, fmaxf(cur_attenuation.x(), fmaxf(cur_attenuation.y(), cur_attenuation.z())));
            if (curand_uniform(rand_state) > continuation_prob) {
                return color(0, 0, 0);
            }
            cur_attenuation = cur_attenuation / continuation_prob;
        }
        
        if (cur_attenuation.length_squared() < 0.01f) {
            return color(0, 0, 0);
        }
        
        HitRecord rec;
        bool hit_anything = false;
        float closest_so_far = infinity;
        
        for (int i = 0; i < d_params.num_spheres; i++) {
            HitRecord temp_rec;
            if (d_params.spheres[i].hit(cur_ray, interval(0.001f, closest_so_far), temp_rec)) {
                hit_anything = true;
                closest_so_far = temp_rec.t;
                rec = temp_rec;
            }
        }
        
        if (d_params.bvh_root >= 0) {
            HitRecord temp_rec;
            if (bvh_hit(d_params.bvh_nodes, d_params.bvh_root, d_params.triangles, cur_ray, 
                       interval(0.001f, closest_so_far), temp_rec)) {
                hit_anything = true;
                closest_so_far = temp_rec.t;
                rec = temp_rec;
            }
        }
        
        if (hit_anything) {
            ray scattered;
            color attenuation;
            
            if (scatter(d_params.materials[rec.mat_idx], cur_ray, rec, attenuation, scattered, rand_state)) {
                cur_attenuation = cur_attenuation * attenuation;
                cur_ray = scattered;
            } else {
                return color(0, 0, 0);
            }
        } else {
            vec3 unit_direction = unit_vector(cur_ray.direction());
            auto a = 0.5f * (unit_direction.y() + 1.0f);
            color sky = (1.0f - a) * color(1.0, 1.0, 1.0) + a * color(0.5, 0.7, 1.0);
            return cur_attenuation * sky;
        }
    }
    
    return color(0, 0, 0);
}

__global__ void render_kernel(unsigned char* output, int samples_per_pixel, curandState* rand_states) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (i >= d_params.image_width || j >= d_params.image_height) return;
    
    int pixel_idx = j * d_params.image_width + i;
    curandState local_rand_state = rand_states[pixel_idx];
    
    color pixel_color(0, 0, 0);
    
    camera cam;
    cam.center = point3(d_params.camera_center[0], d_params.camera_center[1], d_params.camera_center[2]);
    cam.pixel00_loc = point3(d_params.pixel00_loc[0], d_params.pixel00_loc[1], d_params.pixel00_loc[2]);
    cam.pixel_delta_u = vec3(d_params.pixel_delta_u[0], d_params.pixel_delta_u[1], d_params.pixel_delta_u[2]);
    cam.pixel_delta_v = vec3(d_params.pixel_delta_v[0], d_params.pixel_delta_v[1], d_params.pixel_delta_v[2]);
    cam.u = vec3(d_params.camera_u[0], d_params.camera_u[1], d_params.camera_u[2]);
    cam.v = vec3(d_params.camera_v[0], d_params.camera_v[1], d_params.camera_v[2]);
    cam.w = vec3(d_params.camera_w[0], d_params.camera_w[1], d_params.camera_w[2]);
    cam.defocus_disk_u = vec3(d_params.defocus_disk_u[0], d_params.defocus_disk_u[1], d_params.defocus_disk_u[2]);
    cam.defocus_disk_v = vec3(d_params.defocus_disk_v[0], d_params.defocus_disk_v[1], d_params.defocus_disk_v[2]);
    cam.defocus_angle = d_params.defocus_angle;
    
    for (int s = 0; s < samples_per_pixel; s++) {
        ray r = cam.get_ray(i, j, &local_rand_state);
        pixel_color += ray_color(r, d_params.max_depth, &local_rand_state);
    }
    
    float scale = 1.0f / samples_per_pixel;
    color final_color = scale * pixel_color;
    
    int byte_idx = pixel_idx * 4;
    write_color_bgra(output, byte_idx, final_color);
    
    rand_states[pixel_idx] = local_rand_state;
}

__global__ void render_kernel_progressive(unsigned char* output, curandState* rand_states,
                                          int sample_start, int sample_count, int total_samples) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    
    if (i >= d_params.image_width || j >= d_params.image_height) return;
    
    int pixel_idx = j * d_params.image_width + i;
    curandState local_rand_state = rand_states[pixel_idx];
    
    camera cam;
    cam.center = point3(d_params.camera_center[0], d_params.camera_center[1], d_params.camera_center[2]);
    cam.pixel00_loc = point3(d_params.pixel00_loc[0], d_params.pixel00_loc[1], d_params.pixel00_loc[2]);
    cam.pixel_delta_u = vec3(d_params.pixel_delta_u[0], d_params.pixel_delta_u[1], d_params.pixel_delta_u[2]);
    cam.pixel_delta_v = vec3(d_params.pixel_delta_v[0], d_params.pixel_delta_v[1], d_params.pixel_delta_v[2]);
    cam.u = vec3(d_params.camera_u[0], d_params.camera_u[1], d_params.camera_u[2]);
    cam.v = vec3(d_params.camera_v[0], d_params.camera_v[1], d_params.camera_v[2]);
    cam.w = vec3(d_params.camera_w[0], d_params.camera_w[1], d_params.camera_w[2]);
    cam.defocus_disk_u = vec3(d_params.defocus_disk_u[0], d_params.defocus_disk_u[1], d_params.defocus_disk_u[2]);
    cam.defocus_disk_v = vec3(d_params.defocus_disk_v[0], d_params.defocus_disk_v[1], d_params.defocus_disk_v[2]);
    cam.defocus_angle = d_params.defocus_angle;
    
    int byte_idx = pixel_idx * 4;
    color accumulated_color;
    if (sample_start > 0) {
        float b_gamma = output[byte_idx + 0] / 255.0f;
        float g_gamma = output[byte_idx + 1] / 255.0f;
        float r_gamma = output[byte_idx + 2] / 255.0f;
        
        accumulated_color = color(gamma_to_linear(r_gamma), 
                                  gamma_to_linear(g_gamma), 
                                  gamma_to_linear(b_gamma)) * sample_start;
    } else {
        accumulated_color = color(0, 0, 0);
    }
    
    for (int s = 0; s < sample_count; s++) {
        ray r = cam.get_ray(i, j, &local_rand_state);
        
        ray cur_ray = r;
        color cur_attenuation(1.0f, 1.0f, 1.0f);
        
        for (int d = 0; d < d_params.max_depth; d++) {
            if (d >= 1) {
                float continuation_prob = fminf(0.9f, fmaxf(cur_attenuation.x(), fmaxf(cur_attenuation.y(), cur_attenuation.z())));
                if (curand_uniform(&local_rand_state) > continuation_prob) break;
                cur_attenuation = cur_attenuation / continuation_prob;
            }
            
            if (cur_attenuation.length_squared() < 0.01f) break;
            
            HitRecord rec;
            bool hit_anything = false;
            float closest_so_far = infinity;
            
            if (d_params.bvh_root >= 0) {
                HitRecord temp_rec;
                if (bvh_hit(d_params.bvh_nodes, d_params.bvh_root, d_params.triangles, cur_ray, 
                           interval(0.001f, closest_so_far), temp_rec)) {
                    hit_anything = true;
                    closest_so_far = temp_rec.t;
                    rec = temp_rec;
                }
            }
            
            if (hit_anything) {
                ray scattered;
                color attenuation;
                
                if (scatter(d_params.materials[rec.mat_idx], cur_ray, rec, attenuation, scattered, &local_rand_state)) {
                    cur_attenuation = cur_attenuation * attenuation;
                    cur_ray = scattered;
                } else {
                    break;
                }
            } else {
                vec3 unit_direction = unit_vector(cur_ray.direction());
                auto a = 0.5f * (unit_direction.y() + 1.0f);
                color sky = (1.0f - a) * color(1.0, 1.0, 1.0) + a * color(0.5, 0.7, 1.0);
                accumulated_color += cur_attenuation * sky;
                break;
            }
        }
    }
    
    float scale = 1.0f / (sample_start + sample_count);
    color final_color = scale * accumulated_color;
    
    write_color_bgra(output, byte_idx, final_color);
    
    rand_states[pixel_idx] = local_rand_state;
}

#define CUDA_CHECK(call) \
    do { \
        cudaError_t err = call; \
        if (err != cudaSuccess) { \
            fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(err)); \
            return false; \
        } \
    } while(0)

extern "C" bool cuda_render(
    unsigned char* h_output,           
    int image_width,
    int image_height,
    int samples_per_pixel,
    int max_depth,
    const float* cam_data,
    const sphere* h_spheres,
    int num_spheres,
    const Material* h_materials,
    int num_materials
) {
    unsigned char* d_output;
    sphere* d_spheres;
    Material* d_materials;
    curandState* d_rand_states;
    
    size_t output_size = image_width * image_height * 4;
    size_t rand_state_size = image_width * image_height * sizeof(curandState);
    
    CUDA_CHECK(cudaMalloc(&d_output, output_size));
    CUDA_CHECK(cudaMalloc(&d_spheres, num_spheres * sizeof(sphere)));
    CUDA_CHECK(cudaMalloc(&d_materials, num_materials * sizeof(Material)));
    CUDA_CHECK(cudaMalloc(&d_rand_states, rand_state_size));
    
    CUDA_CHECK(cudaMemcpy(d_spheres, h_spheres, num_spheres * sizeof(sphere), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_materials, h_materials, num_materials * sizeof(Material), cudaMemcpyHostToDevice));
    
    camera cam;
    cam.center = point3(cam_data[0], cam_data[1], cam_data[2]);
    cam.pixel00_loc = point3(cam_data[3], cam_data[4], cam_data[5]);
    cam.pixel_delta_u = vec3(cam_data[6], cam_data[7], cam_data[8]);
    cam.pixel_delta_v = vec3(cam_data[9], cam_data[10], cam_data[11]);
    cam.u = vec3(cam_data[12], cam_data[13], cam_data[14]);
    cam.v = vec3(cam_data[15], cam_data[16], cam_data[17]);
    cam.w = vec3(cam_data[18], cam_data[19], cam_data[20]);
    cam.defocus_disk_u = vec3(cam_data[21], cam_data[22], cam_data[23]);
    cam.defocus_disk_v = vec3(cam_data[24], cam_data[25], cam_data[26]);
    cam.defocus_angle = cam_data[27];
    cam.image_width = image_width;
    cam.image_height = image_height;
    cam.samples_per_pixel = samples_per_pixel;
    cam.max_depth = max_depth;
    
    dim3 blocks_init((image_width + 15) / 16, (image_height + 15) / 16);
    dim3 threads_init(16, 16);
    
    unsigned long long seed = (unsigned long long)time(nullptr);
    init_curand_states<<<blocks_init, threads_init>>>(d_rand_states, image_width, image_height, seed);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    dim3 blocks((image_width + 15) / 16, (image_height + 15) / 16);
    dim3 threads(16, 16);
    
    BVHNode* d_bvh_nodes = nullptr;
    triangle* d_triangles = nullptr;
    cudaMalloc(&d_bvh_nodes, sizeof(BVHNode));
    cudaMalloc(&d_triangles, sizeof(triangle));
    
    RenderParams h_params;
    h_params.spheres = d_spheres;
    h_params.bvh_nodes = d_bvh_nodes;
    h_params.triangles = d_triangles;
    h_params.materials = d_materials;
    h_params.camera_center[0] = cam.center.x(); h_params.camera_center[1] = cam.center.y(); h_params.camera_center[2] = cam.center.z();
    h_params.pixel00_loc[0] = cam.pixel00_loc.x(); h_params.pixel00_loc[1] = cam.pixel00_loc.y(); h_params.pixel00_loc[2] = cam.pixel00_loc.z();
    h_params.pixel_delta_u[0] = cam.pixel_delta_u.x(); h_params.pixel_delta_u[1] = cam.pixel_delta_u.y(); h_params.pixel_delta_u[2] = cam.pixel_delta_u.z();
    h_params.pixel_delta_v[0] = cam.pixel_delta_v.x(); h_params.pixel_delta_v[1] = cam.pixel_delta_v.y(); h_params.pixel_delta_v[2] = cam.pixel_delta_v.z();
    h_params.camera_u[0] = cam.u.x(); h_params.camera_u[1] = cam.u.y(); h_params.camera_u[2] = cam.u.z();
    h_params.camera_v[0] = cam.v.x(); h_params.camera_v[1] = cam.v.y(); h_params.camera_v[2] = cam.v.z();
    h_params.camera_w[0] = cam.w.x(); h_params.camera_w[1] = cam.w.y(); h_params.camera_w[2] = cam.w.z();
    h_params.defocus_disk_u[0] = cam.defocus_disk_u.x(); h_params.defocus_disk_u[1] = cam.defocus_disk_u.y(); h_params.defocus_disk_u[2] = cam.defocus_disk_u.z();
    h_params.defocus_disk_v[0] = cam.defocus_disk_v.x(); h_params.defocus_disk_v[1] = cam.defocus_disk_v.y(); h_params.defocus_disk_v[2] = cam.defocus_disk_v.z();
    h_params.defocus_angle = cam.defocus_angle;
    h_params.image_width = image_width;
    h_params.image_height = image_height;
    h_params.num_spheres = num_spheres;
    h_params.num_triangles = 0;
    h_params.bvh_root = -1;
    h_params.max_depth = max_depth;
    CUDA_CHECK(cudaMemcpyToSymbol(d_params, &h_params, sizeof(RenderParams)));
    
    render_kernel<<<blocks, threads>>>(d_output, samples_per_pixel, d_rand_states);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    cudaFree(d_bvh_nodes);
    cudaFree(d_triangles);
    
    CUDA_CHECK(cudaMemcpy(h_output, d_output, output_size, cudaMemcpyDeviceToHost));
    
    cudaFree(d_output);
    cudaFree(d_spheres);
    cudaFree(d_materials);
    cudaFree(d_rand_states);
    
    return true;
}

extern "C" bool cuda_render_progressive(
    unsigned char* d_output,
    int image_width,
    int image_height,
    int total_samples_per_pixel,
    int max_depth,
    const float* cam_data,
    const sphere* h_spheres,
    int num_spheres,
    const BVHNode* h_bvh_nodes,
    int bvh_root,
    int num_bvh_nodes,
    const triangle* h_triangles,
    int num_triangles,
    const Material* h_materials,
    int num_materials,
    int sample_start,
    int sample_count
) {
    static sphere* d_spheres = nullptr;
    static BVHNode* d_bvh_nodes = nullptr;
    static triangle* d_triangles = nullptr;
    static Material* d_materials = nullptr;
    static curandState* d_rand_states = nullptr;
    static int prev_width = 0, prev_height = 0;
    static int prev_num_triangles = 0;
    static int prev_num_bvh_nodes = 0;
    static bool initialized = false;
    
    if (!initialized || prev_width != image_width || prev_height != image_height || 
        prev_num_triangles != num_triangles || prev_num_bvh_nodes != num_bvh_nodes) {
        if (d_spheres) cudaFree(d_spheres);
        if (d_bvh_nodes) cudaFree(d_bvh_nodes);
        if (d_triangles) cudaFree(d_triangles);
        if (d_materials) cudaFree(d_materials);
        if (d_rand_states) cudaFree(d_rand_states);
        
        size_t rand_state_size = image_width * image_height * sizeof(curandState);
        
        CUDA_CHECK(cudaMalloc(&d_spheres, num_spheres * sizeof(sphere)));
        CUDA_CHECK(cudaMalloc(&d_bvh_nodes, num_bvh_nodes * sizeof(BVHNode)));
        CUDA_CHECK(cudaMalloc(&d_triangles, num_triangles * sizeof(triangle)));
        CUDA_CHECK(cudaMalloc(&d_materials, num_materials * sizeof(Material)));
        CUDA_CHECK(cudaMalloc(&d_rand_states, rand_state_size));
        
        CUDA_CHECK(cudaMemcpy(d_spheres, h_spheres, num_spheres * sizeof(sphere), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bvh_nodes, h_bvh_nodes, num_bvh_nodes * sizeof(BVHNode), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_triangles, h_triangles, num_triangles * sizeof(triangle), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_materials, h_materials, num_materials * sizeof(Material), cudaMemcpyHostToDevice));
        
        dim3 blocks_init((image_width + 15) / 16, (image_height + 15) / 16);
        dim3 threads_init(16, 16);
        
        unsigned long long seed = (unsigned long long)time(nullptr);
        init_curand_states<<<blocks_init, threads_init>>>(d_rand_states, image_width, image_height, seed);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        
        prev_width = image_width;
        prev_height = image_height;
        prev_num_triangles = num_triangles;
        prev_num_bvh_nodes = num_bvh_nodes;
        initialized = true;
    }
    
    RenderParams h_params;
    h_params.spheres = d_spheres;
    h_params.bvh_nodes = d_bvh_nodes;
    h_params.triangles = d_triangles;
    h_params.materials = d_materials;
    h_params.camera_center[0] = cam_data[0]; h_params.camera_center[1] = cam_data[1]; h_params.camera_center[2] = cam_data[2];
    h_params.pixel00_loc[0] = cam_data[3]; h_params.pixel00_loc[1] = cam_data[4]; h_params.pixel00_loc[2] = cam_data[5];
    h_params.pixel_delta_u[0] = cam_data[6]; h_params.pixel_delta_u[1] = cam_data[7]; h_params.pixel_delta_u[2] = cam_data[8];
    h_params.pixel_delta_v[0] = cam_data[9]; h_params.pixel_delta_v[1] = cam_data[10]; h_params.pixel_delta_v[2] = cam_data[11];
    h_params.camera_u[0] = cam_data[12]; h_params.camera_u[1] = cam_data[13]; h_params.camera_u[2] = cam_data[14];
    h_params.camera_v[0] = cam_data[15]; h_params.camera_v[1] = cam_data[16]; h_params.camera_v[2] = cam_data[17];
    h_params.camera_w[0] = cam_data[18]; h_params.camera_w[1] = cam_data[19]; h_params.camera_w[2] = cam_data[20];
    h_params.defocus_disk_u[0] = cam_data[21]; h_params.defocus_disk_u[1] = cam_data[22]; h_params.defocus_disk_u[2] = cam_data[23];
    h_params.defocus_disk_v[0] = cam_data[24]; h_params.defocus_disk_v[1] = cam_data[25]; h_params.defocus_disk_v[2] = cam_data[26];
    h_params.defocus_angle = cam_data[27];
    h_params.image_width = image_width;
    h_params.image_height = image_height;
    h_params.num_spheres = num_spheres;
    h_params.num_triangles = num_triangles;
    h_params.bvh_root = bvh_root;
    h_params.max_depth = max_depth;
    CUDA_CHECK(cudaMemcpyToSymbol(d_params, &h_params, sizeof(RenderParams)));
    
    dim3 blocks((image_width + 15) / 16, (image_height + 15) / 16);
    dim3 threads(16, 16);
    
    render_kernel_progressive<<<blocks, threads>>>(d_output, d_rand_states, 
                                                   sample_start, sample_count, total_samples_per_pixel);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    
    return true;
}
