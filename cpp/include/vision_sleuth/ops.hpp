#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace vision_sleuth::ops {

struct ComponentStats {
    std::int64_t area = 0;
    double centroid_x = 0.0;
    double centroid_y = 0.0;
    int bbox_x0 = 0;
    int bbox_y0 = 0;
    int bbox_x1 = 0;
    int bbox_y1 = 0;
    std::int64_t perimeter = 0;
};

struct ConnectedComponentsResult {
    std::vector<std::uint8_t> filtered_mask;
    std::vector<ComponentStats> components;
    int height = 0;
    int width = 0;
};

std::vector<std::int64_t> nms_impl(
    const double* boxes,
    const double* scores,
    std::size_t n,
    double iou_threshold);

std::pair<std::vector<std::int64_t>, std::vector<double>> soft_nms_impl(
    const double* boxes,
    const double* scores,
    std::size_t n,
    double sigma,
    double iou_threshold,
    double score_threshold,
    const std::string& method);

ConnectedComponentsResult mask_connected_components_impl(
    const std::uint8_t* mask,
    int height,
    int width,
    std::int64_t min_area,
    int connectivity);

std::vector<std::int32_t> som_greedy_layout_impl(
    const double* boxes,
    const std::int32_t* tag_sizes,
    std::size_t n,
    int image_width,
    int image_height);

}  // namespace vision_sleuth::ops
