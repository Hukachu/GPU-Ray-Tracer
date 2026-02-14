#ifndef OBJ_LOADER_H
#define OBJ_LOADER_H

#include <vector>
#include <string>
#include <fstream>
#include <sstream>
#include <iostream>
#include <cstring>
#include <algorithm>

class OBJLoader {
public:
    static bool load(const std::string& filepath, std::vector<double>& vertices, std::vector<int>& indices) {
        std::ifstream file(filepath, std::ios::binary);
        if (!file.is_open()) {
            std::cerr << "Failed to open OBJ file: " << filepath << std::endl;
            return false;
        }
        
        file.seekg(0, std::ios::end);
        size_t file_size = file.tellg();
        file.seekg(0, std::ios::beg);
        
        std::vector<char> buffer(file_size + 1);
        file.read(buffer.data(), file_size);
        buffer[file_size] = '\0';
        file.close();
        
        int v_count = 0, f_count = 0;
        const char* ptr = buffer.data();
        while (*ptr) {
            if (*ptr == 'v' && (ptr == buffer.data() || *(ptr - 1) == '\n') && *(ptr + 1) == ' ') v_count++;
            if (*ptr == 'f' && (ptr == buffer.data() || *(ptr - 1) == '\n') && *(ptr + 1) == ' ') f_count++;
            ptr++;
        }
        
        vertices.clear();
        vertices.reserve(v_count * 3);
        indices.clear();
        indices.reserve(f_count * 3);
        
        ptr = buffer.data();
        while (*ptr) {
            while (*ptr == ' ' || *ptr == '\t' || *ptr == '\r') ptr++;
            
            if (*ptr == 'v' && *(ptr + 1) == ' ') {
                ptr += 2;
                double x = fast_atof(&ptr);
                double y = fast_atof(&ptr);
                double z = fast_atof(&ptr);
                vertices.push_back(x);
                vertices.push_back(y);
                vertices.push_back(z);
            } else if (*ptr == 'f' && *(ptr + 1) == ' ') {
                ptr += 2;
                int face_indices[16];
                int face_count = 0;
                
                while (*ptr && *ptr != '\n' && face_count < 16) {
                    while (*ptr == ' ' || *ptr == '\t') ptr++;
                    if (*ptr == '\n' || *ptr == '\0') break;
                    
                    int v_idx = fast_atoi(&ptr) - 1;
                    face_indices[face_count++] = v_idx;
                    
                    while (*ptr && *ptr != ' ' && *ptr != '\t' && *ptr != '\n') ptr++;
                }
                
                for (int i = 1; i + 1 < face_count; i++) {
                    indices.push_back(face_indices[0]);
                    indices.push_back(face_indices[i]);
                    indices.push_back(face_indices[i + 1]);
                }
            }
            
            while (*ptr && *ptr != '\n') ptr++;
            if (*ptr == '\n') ptr++;
        }
        
        std::cout << "Loaded " << vertices.size() / 3 << " vertices, " << indices.size() / 3 << " triangles" << std::endl;
        return true;
    }
    
private:
    static inline int fast_atoi(const char** str) {
        int val = 0;
        bool neg = false;
        
        while (**str == ' ' || **str == '\t') (*str)++;
        
        if (**str == '-') {
            neg = true;
            (*str)++;
        }
        
        while (**str >= '0' && **str <= '9') {
            val = val * 10 + (**str - '0');
            (*str)++;
        }
        
        return neg ? -val : val;
    }
    
    static inline double fast_atof(const char** str) {
        double val = 0.0;
        bool neg = false;
        
        while (**str == ' ' || **str == '\t') (*str)++;
        
        if (**str == '-') {
            neg = true;
            (*str)++;
        }
        
        while (**str >= '0' && **str <= '9') {
            val = val * 10.0 + (**str - '0');
            (*str)++;
        }
        
        if (**str == '.') {
            (*str)++;
            double frac = 0.1;
            while (**str >= '0' && **str <= '9') {
                val += (**str - '0') * frac;
                frac *= 0.1;
                (*str)++;
            }
        }
        
        if (**str == 'e' || **str == 'E') {
            (*str)++;
            int exp = fast_atoi(str);
            double pow10 = 1.0;
            if (exp > 0) {
                for (int i = 0; i < exp; i++) pow10 *= 10.0;
            } else if (exp < 0) {
                for (int i = 0; i > exp; i--) pow10 *= 0.1;
            }
            val *= pow10;
        }
        
        return neg ? -val : val;
    }
};

#endif
