cmake_minimum_required(VERSION 3.20)
project(vision_sleuth_cpp_ops LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_cpp_ops src/ops.cpp)
target_include_directories(_cpp_ops PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")

if(MSVC)
    target_compile_options(_cpp_ops PRIVATE /O2 /fp:precise /W4 /EHsc)
else()
    target_compile_options(_cpp_ops PRIVATE -O3 -Wall -Wextra)
endif()

set(VISION_SLEUTH_OPS_OUT "${CMAKE_CURRENT_SOURCE_DIR}/../src/vision_sleuth/ops")
set_target_properties(_cpp_ops PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${VISION_SLEUTH_OPS_OUT}"
    RUNTIME_OUTPUT_DIRECTORY "${VISION_SLEUTH_OPS_OUT}"
)
foreach(CONFIG_TYPE DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    string(TOUPPER "${CONFIG_TYPE}" CONFIG_UPPER)
    set_target_properties(_cpp_ops PROPERTIES
        "LIBRARY_OUTPUT_DIRECTORY_${CONFIG_UPPER}" "${VISION_SLEUTH_OPS_OUT}"
        "RUNTIME_OUTPUT_DIRECTORY_${CONFIG_UPPER}" "${VISION_SLEUTH_OPS_OUT}"
    )
endforeach()
