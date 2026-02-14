#include <iostream>
#include <vector>
#include <fstream>
#include <chrono>
#include <thread>
#include <atomic>

#define NOMINMAX
#include <windows.h>
#include <GL/gl.h>
#define GL_PIXEL_UNPACK_BUFFER 0x88EC
#define GL_STREAM_DRAW 0x88E0
#define GL_BGRA 0x80E1
typedef void (APIENTRY *PFNGLGENBUFFERSPROC)(GLsizei n, GLuint* buffers);
typedef void (APIENTRY *PFNGLDELETEBUFFERSPROC)(GLsizei n, const GLuint* buffers);
typedef void (APIENTRY *PFNGLBINDBUFFERPROC)(GLenum target, GLuint buffer);
typedef void (APIENTRY *PFNGLBUFFERDATAPROC)(GLenum target, ptrdiff_t size, const void* data, GLenum usage);
static PFNGLGENBUFFERSPROC glGenBuffers = nullptr;
static PFNGLDELETEBUFFERSPROC glDeleteBuffers = nullptr;
static PFNGLBINDBUFFERPROC glBindBuffer = nullptr;
static PFNGLBUFFERDATAPROC glBufferData = nullptr;

#include <cuda_runtime.h>
#include <cuda_gl_interop.h>

#include "sphere.cuh"
#include "triangle.cuh"
#include "material.cuh"
#include "vec3.cuh"
#include "camera.cuh"
#include "rtweekend.cuh"
#include "obj_loader.h"
#include "bvh.cuh"

#include <SFML/Graphics.hpp>
#include <SFML/OpenGL.hpp>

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

struct ModelConfig {
    std::string name;
    point3 position;
    Material material;
    double scale;
};

void load_multiple_models(
    const std::string& model_dir,
    const std::vector<ModelConfig>& models,
    std::vector<triangle>& triangles,
    std::vector<Material>& all_materials) {
    
    for (const auto& model : models) {
        std::string obj_path = model_dir + model.name + ".obj";
        
        std::cout << "\n=== Loading Model: " << model.name << " ===\n";
        std::cout << "Path: " << obj_path << "\n";
        
        std::vector<double> vertices;
        std::vector<int> indices;
        
        if (!OBJLoader::load(obj_path, vertices, indices)) {
            std::cerr << "ERROR: Failed to load: " << obj_path << " (no valid triangles)\n";
            continue;
        }
        
        int mat_id = all_materials.size();
        all_materials.push_back(model.material);
        
        std::cout << "Creating " << indices.size() / 3 << " triangles with material ID " << mat_id << "\n";
        
        size_t model_tri_start = triangles.size();
        
        int valid_triangles = 0;
        for (size_t i = 0; i < indices.size(); i += 3) {
            int i0 = indices[i] * 3;
            int i1 = indices[i + 1] * 3;
            int i2 = indices[i + 2] * 3;
            
            if (i0 + 2 >= (int)vertices.size() || i1 + 2 >= (int)vertices.size() || i2 + 2 >= (int)vertices.size()) {
                std::cerr << "ERROR: Vertex index out of bounds in " << model.name << "\n";
                continue;
            }
            
            point3 v0(
                vertices[i0] * model.scale + model.position.x(),
                vertices[i0 + 1] * model.scale + model.position.y(),
                vertices[i0 + 2] * model.scale + model.position.z()
            );
            point3 v1(
                vertices[i1] * model.scale + model.position.x(),
                vertices[i1 + 1] * model.scale + model.position.y(),
                vertices[i1 + 2] * model.scale + model.position.z()
            );
            point3 v2(
                vertices[i2] * model.scale + model.position.x(),
                vertices[i2 + 1] * model.scale + model.position.y(),
                vertices[i2 + 2] * model.scale + model.position.z()
            );
            
            auto is_invalid = [](const point3& p) {
                return !std::isfinite(p.x()) || !std::isfinite(p.y()) || !std::isfinite(p.z());
            };
            
            if (is_invalid(v0) || is_invalid(v1) || is_invalid(v2)) {
                std::cerr << "WARNING: Skipping degenerate triangle in " << model.name << "\n";
                continue;
            }
            
            triangles.push_back(triangle(v0, v1, v2, mat_id));
            valid_triangles++;
        }
        
        std::cout << "Successfully added " << valid_triangles << " valid triangles\n";
    }
    
    std::cout << "\nTotal triangles: " << triangles.size() << "\n";
    std::cout << "Total materials: " << all_materials.size() << "\n";
}

int main() {
    int image_width = 1280; 
    double aspect_ratio = 16.0 / 9.0;
    int image_height = int(image_width / aspect_ratio);
    double vfov = 45.0;
    int samples_per_frame_moving = 1;     
    int samples_per_frame_still = 20;     
    int max_depth_moving = 5;            
    int max_depth_still = 30;             
    int max_accumulated_samples = 400;   
    
    point3 camera_pos(170, 72, 34);
    point3 camera_target(20, 15, 45);
    vec3 camera_up(0, 1, 0);
    
    vec3 initial_dir = unit_vector(camera_target - camera_pos);
    float yaw = atan2(initial_dir.z(), initial_dir.x()) * 180.0f / pi;   
    float pitch = asin(initial_dir.y()) * 180.0f / pi;   
    float move_speed = 0.15f;
    float mouse_sensitivity = 0.15f;
    
    std::vector<sphere> spheres;
    std::vector<Material> all_materials;
    std::vector<triangle> triangles;
    
    std::vector<ModelConfig> models_to_load = {
        ModelConfig{
            "Stand",
            point3(0, 0, 0),
            Material{LAMBERTIAN, color(0.8, 0.2, 0.2), 0.0, 1.0},
            1.0
        },
        ModelConfig{
            "TV",
            point3(0, 0, 0),
            Material{METAL, color(0.1, 0.1, 0.1), 0.1, 1.0},
            1.0
        },
        ModelConfig{
            "Table",
            point3(0, 0, 0),
            Material{DIELECTRIC, color(1.0, 1.0, 1.0), 0.0, 1.5},
            1.0
        },
        ModelConfig{
            "Sofa",
            point3(0, 0, 0),
            Material{LAMBERTIAN, color(0.2, 0.6, 0.1), 0.0, 1.0},
            1.0
        },
        ModelConfig{
            "Shelf",
            point3(0, 0, 0),
            Material{DIELECTRIC, color(1.0, 1.0, 1.0), 0.0, 1.5},
            1.0
        },
        ModelConfig{
            "Decoration",
            point3(0, 0, 0),
            Material{LAMBERTIAN, color(0.3, 0.1, 0.6), 0.0, 1.0},
            1.0
        },
        ModelConfig{
            "Carpet",
            point3(0, 0, 0),
            Material{METAL, color(0.1, 0.6, 0.9), 0.0, 1.0},
            1.0
        },
        ModelConfig{
            "Floor",
            point3(0, 0, 0),
            Material{DIELECTRIC, color(1.0, 1.0, 1.0), 0.0, 1.5},
            1.0
        },
        ModelConfig{
            "Lamp",
            point3(0, 0, 0),
            Material{LAMBERTIAN, color(1.0, 1.0, 0.5), 0.0, 1.0},
            1.0
        },
        ModelConfig{
            "ShelfDeco",
            point3(0, 0, 0),
            Material{METAL, color(.7, .4, 1), 0.1, 1.0},
            1.0
        }
    };
    
    std::cout << "\n=== Loading OBJ Models ===\n";
    load_multiple_models("./models/", models_to_load, triangles, all_materials);
    
    if (triangles.empty()) {
        std::cerr << "Failed to load any models, exiting...\n";
        return 1;
    }
    
    std::cout << "\n=== Scene Setup Complete ===\n";
    

    
    BVH bvh;
    std::cout << "\n=== BVH Acceleration Structure ===\n";
    std::cout << "Building BVH...\n";
    auto bvh_start = std::chrono::high_resolution_clock::now();
    
    bvh.build(triangles.data(), triangles.size());
    
    auto bvh_end = std::chrono::high_resolution_clock::now();
    auto bvh_duration = std::chrono::duration_cast<std::chrono::milliseconds>(bvh_end - bvh_start);
    
    std::cout << "  BVH construction took " << bvh_duration.count() << " ms\n";
    std::cout << "  BVH nodes: " << bvh.nodes.size() << "\n";
    std::cout << "  BVH root: " << bvh.root_index << "\n";
    
    std::cout << "\n=== MESH SCENE ===\n";
    std::cout << "Total triangles: " << triangles.size() << "\n";
    std::cout << "Total spheres: " << spheres.size() << "\n";
    std::cout << "BVH nodes: " << bvh.nodes.size() << "\n\n";
    std::cout << "BVH nodes: " << bvh.nodes.size() << "\n\n";
    
    std::vector<unsigned char> output(image_width * image_height * 4);
    
    sf::ContextSettings settings;
    settings.depthBits = 24;
    settings.stencilBits = 8;
    settings.antialiasingLevel = 0;
    settings.majorVersion = 2;
    settings.minorVersion = 1;
    
    sf::RenderWindow window(sf::VideoMode(image_width, image_height), "Ray Tracing Interactive", 
                           sf::Style::Default | sf::Style::Resize, settings);
    window.setVerticalSyncEnabled(false);
    window.setFramerateLimit(0);
    window.setActive(true);
    
    glGenBuffers = (PFNGLGENBUFFERSPROC)wglGetProcAddress("glGenBuffers");
    glDeleteBuffers = (PFNGLDELETEBUFFERSPROC)wglGetProcAddress("glDeleteBuffers");
    glBindBuffer = (PFNGLBINDBUFFERPROC)wglGetProcAddress("glBindBuffer");
    glBufferData = (PFNGLBUFFERDATAPROC)wglGetProcAddress("glBufferData");
    
    if (!glGenBuffers || !glDeleteBuffers || !glBindBuffer || !glBufferData) {
        std::cerr << "Failed to load OpenGL buffer extensions!\n";
        return 1;
    }
    
    cudaGLSetGLDevice(0);
    
    unsigned char* d_output;
    cudaMalloc(&d_output, image_width * image_height * 4);
    
    GLuint pbo;
    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, image_width * image_height * 4, nullptr, GL_STREAM_DRAW);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    
    cudaGraphicsResource* cuda_pbo_resource;
    cudaGraphicsGLRegisterBuffer(&cuda_pbo_resource, pbo, cudaGraphicsMapFlagsWriteDiscard);
    
    GLuint gl_tex;
    glGenTextures(1, &gl_tex);
    glBindTexture(GL_TEXTURE_2D, gl_tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, image_width, image_height, 0, GL_BGRA, GL_UNSIGNED_BYTE, nullptr);
    glBindTexture(GL_TEXTURE_2D, 0);
    
    sf::Texture texture;
    texture.create(image_width, image_height);
    sf::Sprite sprite(texture);
    
    bool mouse_captured = false;
    bool need_resize = false;
    int new_width = image_width;
    int new_height = image_height;
    
    std::cout << "=== INTERACTIVE RAY TRACING ===\n";
    std::cout << "Click window to capture mouse\n";
    std::cout << "WASD - Move camera\n";
    std::cout << "Q/E - Move up/down\n";
    std::cout << "Mouse - Look around\n";
    std::cout << "ESC - Release mouse\n";
    std::cout << "Close window to exit\n\n";
    
    int frame_count = 0;
    auto last_fps_time = std::chrono::high_resolution_clock::now();
    int accumulated_samples = 0;
    
    while (window.isOpen()) {
        auto frame_start = std::chrono::high_resolution_clock::now();
        
        if (need_resize) {
            image_width = new_width;
            image_height = new_height;
            
            cudaGraphicsUnregisterResource(cuda_pbo_resource);
            glDeleteBuffers(1, &pbo);
            glDeleteTextures(1, &gl_tex);
            output.resize(image_width * image_height * 4);
            
            glGenBuffers(1, &pbo);
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
            glBufferData(GL_PIXEL_UNPACK_BUFFER, image_width * image_height * 4, nullptr, GL_STREAM_DRAW);
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
            
            cudaGraphicsGLRegisterBuffer(&cuda_pbo_resource, pbo, cudaGraphicsMapFlagsWriteDiscard);
            
            glGenTextures(1, &gl_tex);
            glBindTexture(GL_TEXTURE_2D, gl_tex);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, image_width, image_height, 0, GL_BGRA, GL_UNSIGNED_BYTE, nullptr);
            glBindTexture(GL_TEXTURE_2D, 0);
            
            texture.create(image_width, image_height);
            sprite.setTexture(texture, true);
            sprite.setScale(1.0f, 1.0f);
            
            accumulated_samples = 0;
            need_resize = false;
            
            std::cout << "\nResized to: " << image_width << "x" << image_height << "\n";
        }
        
        sf::Event event;
        while (window.pollEvent(event)) {
            if (event.type == sf::Event::Closed) {
                window.close();
            }
            else if (event.type == sf::Event::Resized) {
                new_width = event.size.width;
                new_height = event.size.height;
                need_resize = true;
                
                sf::FloatRect visibleArea(0, 0, event.size.width, event.size.height);
                window.setView(sf::View(visibleArea));
            }
            else if (event.type == sf::Event::MouseButtonPressed) {
                if (event.mouseButton.button == sf::Mouse::Left) {
                    mouse_captured = true;
                    window.setMouseCursorVisible(false);
                    window.setMouseCursorGrabbed(true);
                    sf::Vector2i center(window.getSize().x / 2, window.getSize().y / 2);
                    sf::Mouse::setPosition(center, window);
                }
            }
            else if (event.type == sf::Event::KeyPressed) {
                if (event.key.code == sf::Keyboard::Escape && mouse_captured) {
                    mouse_captured = false;
                    window.setMouseCursorVisible(true);
                    window.setMouseCursorGrabbed(false);
                }
            }
            else if (event.type == sf::Event::LostFocus) {
                if (mouse_captured) {
                    mouse_captured = false;
                    window.setMouseCursorVisible(true);
                    window.setMouseCursorGrabbed(false);
                }
            }
        }
        
        int mouse_dx = 0, mouse_dy = 0;
        if (mouse_captured && window.hasFocus()) {
            sf::Vector2i center(window.getSize().x / 2, window.getSize().y / 2);
            sf::Vector2i current_mouse = sf::Mouse::getPosition(window);
            mouse_dx = current_mouse.x - center.x;
            mouse_dy = current_mouse.y - center.y;
            
            if (mouse_dx != 0 || mouse_dy != 0) {
                sf::Mouse::setPosition(center, window);
            }
            
            yaw += mouse_dx * mouse_sensitivity;
            pitch -= mouse_dy * mouse_sensitivity;
            
            if (pitch > 89.0f) pitch = 89.0f;
            if (pitch < -89.0f) pitch = -89.0f;
        }
        
        vec3 forward;
        forward[0] = cos(yaw * pi / 180.0) * cos(pitch * pi / 180.0);
        forward[1] = sin(pitch * pi / 180.0);
        forward[2] = sin(yaw * pi / 180.0) * cos(pitch * pi / 180.0);
        forward = unit_vector(forward);
        
        vec3 right = unit_vector(cross(forward, camera_up));
        vec3 up = cross(right, forward);
        
        bool moved = false;
        if (sf::Keyboard::isKeyPressed(sf::Keyboard::W)) {
            camera_pos = camera_pos + forward * move_speed;
            moved = true;
        }
        if (sf::Keyboard::isKeyPressed(sf::Keyboard::S)) {
            camera_pos = camera_pos - forward * move_speed;
            moved = true;
        }
        if (sf::Keyboard::isKeyPressed(sf::Keyboard::A)) {
            camera_pos = camera_pos - right * move_speed;
            moved = true;
        }
        if (sf::Keyboard::isKeyPressed(sf::Keyboard::D)) {
            camera_pos = camera_pos + right * move_speed;
            moved = true;
        }
        if (sf::Keyboard::isKeyPressed(sf::Keyboard::Q)) {
            camera_pos = camera_pos - up * move_speed;
            moved = true;
        }
        if (sf::Keyboard::isKeyPressed(sf::Keyboard::E)) {
            camera_pos = camera_pos + up * move_speed;
            moved = true;
        }
        
        if (moved || mouse_dx != 0 || mouse_dy != 0) {
            accumulated_samples = 0;
        }
        
        if (accumulated_samples < max_accumulated_samples) {
            bool is_moving = (moved || mouse_dx != 0 || mouse_dy != 0);
            int samples_this_frame = is_moving ? samples_per_frame_moving : samples_per_frame_still;
            int depth_this_frame = is_moving ? max_depth_moving : max_depth_still;
            
            camera_target = camera_pos + forward;
            
            float cam_data[28];
            setup_camera(cam_data, image_width, aspect_ratio, vfov,
                         camera_pos, camera_target, camera_up,
                         0.0f, 10.0f);
            
            unsigned char* d_pbo_ptr;
            size_t num_bytes;
            cudaGraphicsMapResources(1, &cuda_pbo_resource, 0);
            cudaGraphicsResourceGetMappedPointer((void**)&d_pbo_ptr, &num_bytes, cuda_pbo_resource);
            
            bool success = cuda_render_progressive(
                d_pbo_ptr,
                image_width,
                image_height,
                accumulated_samples + samples_this_frame,
                depth_this_frame,
                cam_data,
                nullptr,
                0,
                bvh.nodes.data(),
                bvh.root_index,
                int(bvh.nodes.size()),
                triangles.data(),
                int(triangles.size()),
                all_materials.data(),
                int(all_materials.size()),
                accumulated_samples,
                samples_this_frame
            );
            
            cudaGraphicsUnmapResources(1, &cuda_pbo_resource, 0);
            
            if (!success) {
                std::cerr << "Rendering failed!\n";
                break;
            }
            
            glBindTexture(GL_TEXTURE_2D, gl_tex);
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, image_width, image_height, GL_BGRA, GL_UNSIGNED_BYTE, 0);
            glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
            
            glGetTexImage(GL_TEXTURE_2D, 0, GL_RGBA, GL_UNSIGNED_BYTE, output.data());
            glBindTexture(GL_TEXTURE_2D, 0);
            
            texture.update(output.data());
            sprite.setTexture(texture);
            sprite.setScale(1.0f, 1.0f);
            
            accumulated_samples += samples_this_frame;
        }
        
        window.clear();
        window.draw(sprite);
        window.display();
        
        frame_count++;
        auto now = std::chrono::high_resolution_clock::now();
        auto fps_duration = std::chrono::duration_cast<std::chrono::milliseconds>(now - last_fps_time);
        if (fps_duration.count() >= 1000) {
            double fps = frame_count * 1000.0 / fps_duration.count();
            std::cout << "\rFPS: " << (int)fps << " | Samples: " << accumulated_samples 
                      << "/" << max_accumulated_samples << " | Pos: (" 
                      << (int)camera_pos.x() << ", " << (int)camera_pos.y() << ", " << (int)camera_pos.z() << ")    " << std::flush;
            frame_count = 0;
            last_fps_time = now;
        }
    }
    
    cudaGraphicsUnregisterResource(cuda_pbo_resource);
    glDeleteBuffers(1, &pbo);
    glDeleteTextures(1, &gl_tex);
    cudaFree(d_output);
    
    return 0;
}
