cmake_minimum_required(VERSION 3.20)

set(CMAKE_CUDA_ARCHITECTURES 89)

project(RayTracing CXX CUDA)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CUDA_STANDARD 17)

find_package(CUDAToolkit REQUIRED)

find_package(OpenMP)

set(SFML_ROOT "C:/SFML-2.6.1" CACHE PATH "SFML root directory")
find_package(SFML 2.5 COMPONENTS system window graphics REQUIRED)
if(NOT SFML_FOUND)
    message(FATAL_ERROR "SFML not found via find_package, trying manual paths...")
    find_path(SFML_INCLUDE_DIR SFML/Graphics.hpp
        HINTS
        ${SFML_ROOT}/include
        "C:/SFML-2.6.1/include"
        REQUIRED
    )
    find_library(SFML_SYSTEM_LIBRARY_DEBUG sfml-system-d
        HINTS ${SFML_ROOT}/lib "C:/SFML-2.6.1/lib"
        REQUIRED
    )
    find_library(SFML_SYSTEM_LIBRARY_RELEASE sfml-system
        HINTS ${SFML_ROOT}/lib "C:/SFML-2.6.1/lib"
        REQUIRED
    )
    find_library(SFML_WINDOW_LIBRARY_DEBUG sfml-window-d
        HINTS ${SFML_ROOT}/lib "C:/SFML-2.6.1/lib"
        REQUIRED
    )
    find_library(SFML_WINDOW_LIBRARY_RELEASE sfml-window
        HINTS ${SFML_ROOT}/lib "C:/SFML-2.6.1/lib"
        REQUIRED
    )
    find_library(SFML_GRAPHICS_LIBRARY_DEBUG sfml-graphics-d
        HINTS ${SFML_ROOT}/lib "C:/SFML-2.6.1/lib"
        REQUIRED
    )
    find_library(SFML_GRAPHICS_LIBRARY_RELEASE sfml-graphics
        HINTS ${SFML_ROOT}/lib "C:/SFML-2.6.1/lib"
        REQUIRED
    )
    
    if(SFML_INCLUDE_DIR AND SFML_SYSTEM_LIBRARY_RELEASE)
        set(SFML_FOUND TRUE)
        message(STATUS "Found SFML at ${SFML_INCLUDE_DIR}")
    else()
        message(FATAL_ERROR "SFML is REQUIRED but was not found. Please install SFML to C:/SFML-2.6.1 or set SFML_ROOT")
    endif()
endif()

add_executable(RayTracingInteractive src/main_interactive.cpp src/render_kernel.cu)

add_custom_command(TARGET RayTracingInteractive POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
    ${CMAKE_SOURCE_DIR}/models
    $<TARGET_FILE_DIR:RayTracingInteractive>/models
    COMMENT "Copying models folder to build directory"
)

target_link_libraries(RayTracingInteractive PRIVATE CUDA::cudart CUDA::curand)

if(TARGET sfml-graphics)
    target_link_libraries(RayTracingInteractive PRIVATE sfml-system sfml-window sfml-graphics opengl32)
    message(STATUS "RayTracingInteractive will use SFML for windowing")
    
    if(WIN32)
        file(GLOB SFML_DLLS "${SFML_ROOT}/bin/*.dll")
        foreach(DLL ${SFML_DLLS})
            add_custom_command(TARGET RayTracingInteractive POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different ${DLL} $<TARGET_FILE_DIR:RayTracingInteractive>
                COMMENT "Copying SFML DLL: ${DLL}"
            )
        endforeach()
    endif()
elseif(SFML_INCLUDE_DIR AND SFML_SYSTEM_LIBRARY_RELEASE)
    target_include_directories(RayTracingInteractive PRIVATE ${SFML_INCLUDE_DIR})
    target_link_libraries(RayTracingInteractive PRIVATE 
        debug ${SFML_SYSTEM_LIBRARY_DEBUG} optimized ${SFML_SYSTEM_LIBRARY_RELEASE}
        debug ${SFML_WINDOW_LIBRARY_DEBUG} optimized ${SFML_WINDOW_LIBRARY_RELEASE}
        debug ${SFML_GRAPHICS_LIBRARY_DEBUG} optimized ${SFML_GRAPHICS_LIBRARY_RELEASE}
        winmm opengl32
    )
    message(STATUS "RayTracingInteractive will use SFML for windowing (manual paths)")
    if(WIN32)
        file(GLOB SFML_DLLS "${SFML_ROOT}/bin/*.dll")
        foreach(DLL ${SFML_DLLS})
            add_custom_command(TARGET RayTracingInteractive POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different ${DLL} $<TARGET_FILE_DIR:RayTracingInteractive>
                COMMENT "Copying SFML DLL: ${DLL}"
            )
        endforeach()
    endif()
else()
    message(FATAL_ERROR "SFML is REQUIRED but was not configured properly")
endif()

if(OpenMP_CXX_FOUND)
    target_link_libraries(RayTracingInteractive PRIVATE OpenMP::OpenMP_CXX)
endif()

set_target_properties(RayTracingInteractive PROPERTIES
    CUDA_SEPARABLE_COMPILATION OFF
)

if (MSVC)
else()
  target_compile_options(RayTracingInteractive PRIVATE
    $<$<CONFIG:Release>:-O3 -fno-vectorize -march=native>
    $<$<CONFIG:RelWithDebInfo>:-O3 -march=native>
    $<$<CONFIG:MinSizeRel>:-Os -march=native>
  )
endif()
