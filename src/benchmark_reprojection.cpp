#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <chrono>
#include <vector>
#include <cuda_runtime.h>

#include "sphere.cuh"
#include "triangle.cuh"
#include "material.cuh"
#include "vec3.cuh"
#include "camera.cuh"
#include "rtweekend.cuh"
#include "bvh.cuh"
#include "obj_loader.h"

extern "C" bool cuda_render_progressive(
    unsigned char* d_output,
    int image_width,
    int image_height,
    int samples_per_pixel,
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
);

void setup_camera(float* cam_data, int image_width, float aspect_ratio, float vfov, 
                  const point3& lookfrom, const point3& lookat, const vec3& vup,
                  float defocus_angle, float focus_dist) {
    vec3 w = unit_vector(lookfrom - lookat);
    vec3 u = unit_vector(cross(vup, w));
    vec3 v = cross(w, u);
    point3 center = lookfrom;
    float theta = degrees_to_radians(vfov);
    float h = tanf(theta / 2.0f);
    float viewport_height = 2.0f * h * focus_dist;
    float viewport_width = viewport_height * aspect_ratio;
    vec3 viewport_u = viewport_width * u;
    vec3 viewport_v = viewport_height * -v;
    int image_height = int(image_width / aspect_ratio);
    if (image_height < 1) image_height = 1;
    vec3 pixel_delta_u = viewport_u / image_width;
    vec3 pixel_delta_v = viewport_v / image_height;
    point3 viewport_upper_left = center - (focus_dist * w) - viewport_u / 2.0f - viewport_v / 2.0f;
    point3 pixel00_loc = viewport_upper_left + 0.5f * (pixel_delta_u + pixel_delta_v);
    float defocus_radius = focus_dist * tanf(degrees_to_radians(defocus_angle / 2.0f));
    vec3 defocus_disk_u = u * defocus_radius;
    vec3 defocus_disk_v = v * defocus_radius;
    
    cam_data[0] = center.x(); cam_data[1] = center.y(); cam_data[2] = center.z();
    cam_data[3] = pixel00_loc.x(); cam_data[4] = pixel00_loc.y(); cam_data[5] = pixel00_loc.z();
    cam_data[6] = pixel_delta_u.x(); cam_data[7] = pixel_delta_u.y(); cam_data[8] = pixel_delta_u.z();
    cam_data[9] = pixel_delta_v.x(); cam_data[10] = pixel_delta_v.y(); cam_data[11] = pixel_delta_v.z();
    cam_data[12] = u.x(); cam_data[13] = u.y(); cam_data[14] = u.z();
    cam_data[15] = v.x(); cam_data[16] = v.y(); cam_data[17] = v.z();
    cam_data[18] = w.x(); cam_data[19] = w.y(); cam_data[20] = w.z();
    cam_data[21] = defocus_disk_u.x(); cam_data[22] = defocus_disk_u.y(); cam_data[23] = defocus_disk_u.z();
    cam_data[24] = defocus_disk_v.x(); cam_data[25] = defocus_disk_v.y(); cam_data[26] = defocus_disk_v.z();
    cam_data[27] = defocus_angle;
}

int main() {
    int image_width = 1280;
    int image_height = 720;
    float aspect_ratio = float(image_width) / float(image_height);
    
    std::cout << "========================================\n";
    std::cout << "   RAY TRACING PERFORMANCE BENCHMARK\n";
    std::cout << "========================================\n";
    std::cout << "Resolution: " << image_width << "x" << image_height << "\n\n";
    
    std::vector<Material> materials;
    std::vector<triangle> triangles;
    
    std::cout << "Loading all models...\n";
    
    struct ModelInfo {
        std::string name;
        MaterialType mat_type;
        color mat_color;
        float mat_fuzz;
        float mat_ior;
    };
    
    std::vector<ModelInfo> models = {
        {"Stand", LAMBERTIAN, color(0.8, 0.2, 0.2), 0.0, 1.0},
        {"TV", METAL, color(0.1, 0.1, 0.1), 0.1, 1.0},
        {"Table", DIELECTRIC, color(1.0, 1.0, 1.0), 0.0, 1.5},
        {"Sofa", LAMBERTIAN, color(0.2, 0.6, 0.8), 0.0, 1.0},
        {"Shelf", LAMBERTIAN, color(0.8, 0.6, 0.4), 0.0, 1.0},
        {"Decoration", METAL, color(0.9, 0.9, 0.5), 0.05, 1.0},
        {"Carpet", LAMBERTIAN, color(0.7, 0.3, 0.3), 0.0, 1.0},
        {"Floor", LAMBERTIAN, color(0.9, 0.9, 0.9), 0.0, 1.0},
        {"Lamp", METAL, color(0.95, 0.95, 0.95), 0.0, 1.0},
        {"ShelfDeco", LAMBERTIAN, color(0.4, 0.7, 0.5), 0.0, 1.0}
    };
    
    for (const auto& model_info : models) {
        std::cout << "Loading " << model_info.name << ".obj...\n";
        
        int mat_idx = int(materials.size());
        materials.push_back(Material{model_info.mat_type, model_info.mat_color, model_info.mat_fuzz, model_info.mat_ior});
        
        std::string filepath = "../../models/" + model_info.name + ".obj";
        
        std::vector<double> vertices;
        std::vector<int> indices;
        int tri_before = int(triangles.size());
        
        if (!OBJLoader::load(filepath, vertices, indices)) {
            std::cerr << "Warning: Failed to load " << filepath << "\n";
            continue;
        }
        
        for (size_t i = 0; i < indices.size(); i += 3) {
            int i0 = indices[i] * 3;
            int i1 = indices[i+1] * 3;
            int i2 = indices[i+2] * 3;
            
            if (i0 + 2 >= (int)vertices.size() || i1 + 2 >= (int)vertices.size() || i2 + 2 >= (int)vertices.size()) {
                continue;
            }
            
            vec3 v0(vertices[i0], vertices[i0+1], vertices[i0+2]);
            vec3 v1(vertices[i1], vertices[i1+1], vertices[i1+2]);
            vec3 v2(vertices[i2], vertices[i2+1], vertices[i2+2]);
            
            auto is_invalid = [](const vec3& p) {
                return !std::isfinite(p.x()) || !std::isfinite(p.y()) || !std::isfinite(p.z());
            };
            
            if (!is_invalid(v0) && !is_invalid(v1) && !is_invalid(v2)) {
                triangles.push_back(triangle(v0, v1, v2, mat_idx));
            }
        }
        
        int tris_added = int(triangles.size()) - tri_before;
        std::cout << "  Loaded " << tris_added << " triangles\n";
    }
    
    std::cout << "\n========================================\n";
    std::cout << "TOTAL SCENE GEOMETRY\n";
    std::cout << "========================================\n";
    std::cout << "Total triangles: " << triangles.size() << "\n";
    std::cout << "Total materials: " << materials.size() << "\n";
    std::cout << "========================================\n\n";
    
    std::cout << "========================================\n";
    std::cout << "1. BVH CONSTRUCTION\n";
    std::cout << "========================================\n";
    
    auto bvh_start = std::chrono::high_resolution_clock::now();
    BVH bvh;
    bvh.build(triangles.data(), int(triangles.size()));
    auto bvh_end = std::chrono::high_resolution_clock::now();
    auto bvh_ms = std::chrono::duration_cast<std::chrono::milliseconds>(bvh_end - bvh_start).count();
    double bvh_sec = bvh_ms / 1000.0;
    
    std::cout << "Triangles:       " << triangles.size() << "\n";
    std::cout << "BVH Nodes:       " << bvh.nodes.size() << "\n";
    std::cout << "Build Time:      " << bvh_ms << " ms (" << bvh_sec << " sec)\n";
    std::cout << "Triangles/sec:   " << int(triangles.size() / bvh_sec) << "\n";
    std::cout << "========================================\n\n";
    
    unsigned char* d_output;
    size_t output_size = image_width * image_height * 4;
    cudaMalloc(&d_output, output_size);
    
    point3 camera_pos(170, 72, 34);
    point3 camera_target(20, 15, 45);
    vec3 camera_up(0, 1, 0);
    float cam_data[28];
    
    setup_camera(cam_data, image_width, aspect_ratio, 45.0f, camera_pos, camera_target, camera_up, 0.0f, 10.0f);
    
    int samples_per_frame = 1;
    int max_depth = 30;
    int target_samples = 1000;
    
    std::cout << "========================================\n";
    std::cout << "2. PROGRESSIVE SAMPLE ACCUMULATION\n";
    std::cout << "========================================\n";
    std::cout << "Target samples:  " << target_samples << "\n";
    std::cout << "Max ray depth:   " << max_depth << "\n";
    std::cout << "Resolution:      " << image_width << "x" << image_height << "\n\n";
    
    for (int i = 0; i < 3; i++) {
        cuda_render_progressive(
            d_output, image_width, image_height,
            target_samples, max_depth,
            cam_data,
            nullptr, 0,
            bvh.nodes.data(), bvh.root_index, int(bvh.nodes.size()),
            triangles.data(), int(triangles.size()),
            materials.data(), int(materials.size()),
            0, 1
        );
    }
    cudaDeviceSynchronize();
    
    std::cout << "Samples | Elapsed(s) |   FPS   | Samples/sec\n";
    std::cout << "--------+------------+---------+------------\n";
    
    int accumulated_samples = 0;
    int frame_count = 0;
    auto start_time = std::chrono::high_resolution_clock::now();
    int next_report = 50;
    
    while (accumulated_samples < target_samples) {
        cuda_render_progressive(
            d_output, image_width, image_height,
            target_samples, max_depth,
            cam_data,
            nullptr, 0,
            bvh.nodes.data(), bvh.root_index, int(bvh.nodes.size()),
            triangles.data(), int(triangles.size()),
            materials.data(), int(materials.size()),
            accumulated_samples, samples_per_frame
        );
        
        accumulated_samples += samples_per_frame;
        frame_count++;
        
        if (accumulated_samples >= next_report || accumulated_samples >= target_samples) {
            auto now = std::chrono::high_resolution_clock::now();
            auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time).count();
            double elapsed_sec = elapsed_ms / 1000.0;
            double fps = (frame_count * 1000.0) / elapsed_ms;
            double sps = (accumulated_samples * 1000.0) / elapsed_ms;
            
            printf("%7d | %10.2f | %7.1f | %10.1f\n", 
                   accumulated_samples, elapsed_sec, fps, sps);
            
            next_report += 50;
        }
    }
    
    cudaDeviceSynchronize();
    auto end_time = std::chrono::high_resolution_clock::now();
    
    auto total_ms = std::chrono::duration_cast<std::chrono::milliseconds>(end_time - start_time).count();
    double total_sec = total_ms / 1000.0;
    double avg_fps = (frame_count * 1000.0) / total_ms;
    double samples_per_sec = (accumulated_samples * 1000.0) / total_ms;
    double ms_per_sample = double(total_ms) / accumulated_samples;
    double total_rays = double(image_width) * image_height * accumulated_samples;
    double rays_per_sec = total_rays / total_sec;
    
    std::cout << "\n\n========================================\n";
    std::cout << "3. SAMPLE GATHERING PERFORMANCE\n";
    std::cout << "========================================\n";
    std::cout << "Total samples:   " << accumulated_samples << "\n";
    std::cout << "Total frames:    " << frame_count << "\n";
    std::cout << "Total time:      " << total_ms << " ms (" << total_sec << " sec)\n";
    std::cout << "Average FPS:     " << int(avg_fps) << "\n";
    std::cout << "Samples/sec:     " << int(samples_per_sec) << "\n";
    std::cout << "Ms per sample:   " << ms_per_sample << "\n";
    std::cout << "Total rays:      " << int(total_rays / 1000000.0) << " million\n";
    std::cout << "Rays/sec:        " << int(rays_per_sec / 1000000.0) << " million\n";
    std::cout << "========================================\n\n";
    
    std::cout << "========================================\n";
    std::cout << "SUMMARY\n";
    std::cout << "========================================\n";
    std::cout << "1. BVH Build:    " << bvh_ms << " ms (" << triangles.size() << " triangles)\n";
    std::cout << "2. Rendering:    " << int(avg_fps) << " FPS (while gathering samples)\n";
    std::cout << "3. Time for " << accumulated_samples << " samples: " << total_ms << " ms\n";
    std::cout << "========================================\n";
    
    cudaFree(d_output);
    
    return 0;
}
