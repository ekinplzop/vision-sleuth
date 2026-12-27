#include "vision_sleuth/ops.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

namespace vision_sleuth::ops {

namespace {

inline double box_area(const double* b) noexcept {
    const double w = std::max(0.0, b[2] - b[0]);
    const double h = std::max(0.0, b[3] - b[1]);
    return w * h;
}

inline double box_iou(const double* a, double area_a, const double* b, double area_b) noexcept {
    const double ix0 = std::max(a[0], b[0]);
    const double iy0 = std::max(a[1], b[1]);
    const double ix1 = std::min(a[2], b[2]);
    const double iy1 = std::min(a[3], b[3]);
    const double iw = std::max(0.0, ix1 - ix0);
    const double ih = std::max(0.0, iy1 - iy0);
    const double inter = iw * ih;
    const double uni = area_a + area_b - inter;
    return uni > 0.0 ? (inter / uni) : 0.0;
}

class DisjointSet {
public:
    explicit DisjointSet(std::uint32_t max_labels)
        : parent_(max_labels), rank_(max_labels, 0) {
        std::iota(parent_.begin(), parent_.end(), 0U);
    }

    std::uint32_t make_set() {
        const auto id = static_cast<std::uint32_t>(parent_.size());
        parent_.push_back(id);
        rank_.push_back(0);
        return id;
    }

    std::uint32_t find(std::uint32_t x) noexcept {
        std::uint32_t root = x;
        while (parent_[root] != root) {
            root = parent_[root];
        }
        while (parent_[x] != root) {
            const std::uint32_t next = parent_[x];
            parent_[x] = root;
            x = next;
        }
        return root;
    }

    std::uint32_t unite(std::uint32_t a, std::uint32_t b) noexcept {
        std::uint32_t ra = find(a);
        std::uint32_t rb = find(b);
        if (ra == rb) {
            return ra;
        }
        if (rank_[ra] < rank_[rb]) {
            parent_[ra] = rb;
            return rb;
        }
        if (rank_[ra] > rank_[rb]) {
            parent_[rb] = ra;
            return ra;
        }
        parent_[rb] = ra;
        ++rank_[ra];
        return ra;
    }

private:
    std::vector<std::uint32_t> parent_;
    std::vector<std::uint8_t> rank_;
};

struct TagRect {
    std::int32_t x0;
    std::int32_t y0;
    std::int32_t x1;
    std::int32_t y1;
};

inline std::int64_t rect_overlap_area(const TagRect& a, const TagRect& b) noexcept {
    const std::int32_t ix0 = std::max(a.x0, b.x0);
    const std::int32_t iy0 = std::max(a.y0, b.y0);
    const std::int32_t ix1 = std::min(a.x1, b.x1);
    const std::int32_t iy1 = std::min(a.y1, b.y1);
    if (ix1 <= ix0 || iy1 <= iy0) {
        return 0;
    }
    return static_cast<std::int64_t>(ix1 - ix0) * static_cast<std::int64_t>(iy1 - iy0);
}

inline void validate_finite(const double* ptr, std::size_t n, const char* name) {
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(ptr[i])) {
            throw std::invalid_argument(std::string(name) + " must contain only finite values.");
        }
    }
}

inline int py_round_int(double value) noexcept {
    // IEEE 754 default rounding mode is round-to-nearest-even, matching Python's round().
    return static_cast<int>(std::llrint(value));
}

inline int clamp_round_int(double value, int lo, int hi) noexcept {
    // Clamp in double domain first so extreme finite values (e.g. 1e30) never overflow llrint.
    const double d_lo = static_cast<double>(lo);
    const double d_hi = static_cast<double>(hi);
    if (value <= d_lo) {
        return lo;
    }
    if (value >= d_hi) {
        return hi;
    }
    return py_round_int(value);
}

}  // namespace

std::vector<std::int64_t> nms_impl(
    const double* boxes,
    const double* scores,
    std::size_t n,
    double iou_threshold) {
    if (!std::isfinite(iou_threshold)) {
        throw std::invalid_argument("iou_threshold must be finite.");
    }
    if (n == 0) {
        return {};
    }
    validate_finite(boxes, n * 4, "boxes");
    validate_finite(scores, n, "scores");

    std::vector<std::size_t> order(n);
    std::iota(order.begin(), order.end(), 0U);
    std::stable_sort(order.begin(), order.end(), [scores](std::size_t a, std::size_t b) {
        return scores[a] > scores[b];
    });

    std::vector<double> areas(n);
    for (std::size_t i = 0; i < n; ++i) {
        areas[i] = box_area(boxes + i * 4);
    }

    std::vector<std::uint8_t> suppressed(n, 0);
    std::vector<std::int64_t> keep;
    keep.reserve(std::min<std::size_t>(n, 256));

    for (std::size_t p = 0; p < n; ++p) {
        const std::size_t i = order[p];
        if (suppressed[i]) {
            continue;
        }
        keep.push_back(static_cast<std::int64_t>(i));
        const double* bi = boxes + i * 4;
        const double area_i = areas[i];
        for (std::size_t q = p + 1; q < n; ++q) {
            const std::size_t j = order[q];
            if (suppressed[j]) {
                continue;
            }
            const double iou = box_iou(bi, area_i, boxes + j * 4, areas[j]);
            if (iou > iou_threshold) {
                suppressed[j] = 1;
            }
        }
    }
    return keep;
}

std::pair<std::vector<std::int64_t>, std::vector<double>> soft_nms_impl(
    const double* boxes,
    const double* scores,
    std::size_t n,
    double sigma,
    double iou_threshold,
    double score_threshold,
    const std::string& method) {
    const bool use_gaussian = (method == "gaussian");
    const bool use_linear = (method == "linear");
    if (!use_gaussian && !use_linear) {
        throw std::invalid_argument("soft_nms method must be 'gaussian' or 'linear'.");
    }
    if (!std::isfinite(sigma) || !std::isfinite(iou_threshold) || !std::isfinite(score_threshold)) {
        throw std::invalid_argument("sigma, iou_threshold, and score_threshold must be finite.");
    }
    if (use_gaussian && sigma <= 0.0) {
        throw std::invalid_argument("soft_nms sigma must be > 0 for gaussian method.");
    }
    if (n == 0) {
        return {{}, {}};
    }
    validate_finite(boxes, n * 4, "boxes");
    validate_finite(scores, n, "scores");

    std::vector<double> work_scores(scores, scores + n);
    std::vector<double> areas(n);
    std::vector<std::uint8_t> active(n, 1);
    for (std::size_t i = 0; i < n; ++i) {
        areas[i] = box_area(boxes + i * 4);
    }

    std::vector<std::int64_t> keep_indices;
    std::vector<double> keep_scores;
    keep_indices.reserve(n);
    keep_scores.reserve(n);

    for (std::size_t step = 0; step < n; ++step) {
        std::size_t best_idx = n;
        double best_score = -std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < n; ++i) {
            if (active[i] && work_scores[i] > best_score) {
                best_score = work_scores[i];
                best_idx = i;
            }
        }
        if (best_idx == n || best_score < score_threshold) {
            break;
        }

        active[best_idx] = 0;
        keep_indices.push_back(static_cast<std::int64_t>(best_idx));
        keep_scores.push_back(best_score);

        const double* bi = boxes + best_idx * 4;
        const double area_i = areas[best_idx];

        for (std::size_t j = 0; j < n; ++j) {
            if (!active[j]) {
                continue;
            }
            const double iou = box_iou(bi, area_i, boxes + j * 4, areas[j]);
            if (use_gaussian) {
                work_scores[j] *= std::exp(-(iou * iou) / sigma);
            } else if (iou > iou_threshold) {
                work_scores[j] *= (1.0 - iou);
            }
            if (work_scores[j] < score_threshold) {
                active[j] = 0;
            }
        }
    }

    return {std::move(keep_indices), std::move(keep_scores)};
}

ConnectedComponentsResult mask_connected_components_impl(
    const std::uint8_t* mask,
    int height,
    int width,
    std::int64_t min_area,
    int connectivity) {
    if (connectivity != 4 && connectivity != 8) {
        throw std::invalid_argument("connectivity must be 4 or 8.");
    }
    if (min_area < 0) {
        throw std::invalid_argument("min_area must be >= 0.");
    }

    ConnectedComponentsResult out;
    out.height = height;
    out.width = width;
    const std::size_t total = static_cast<std::size_t>(height) * static_cast<std::size_t>(width);
    out.filtered_mask.assign(total, 0);
    if (total == 0) {
        return out;
    }

    // Pass 1: Union-Find provisional labeling.
    std::vector<std::uint32_t> labels(total, 0);
    DisjointSet uf(1);  // label 0 is reserved for background.

    for (int y = 0; y < height; ++y) {
        const std::size_t row_off = static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
        for (int x = 0; x < width; ++x) {
            const std::size_t idx = row_off + static_cast<std::size_t>(x);
            if (mask[idx] == 0) {
                continue;
            }

            std::array<std::uint32_t, 4> neighbors{};
            int n_cnt = 0;

            if (y > 0) {
                const std::uint32_t up = labels[idx - static_cast<std::size_t>(width)];
                if (up != 0) {
                    neighbors[n_cnt++] = up;
                }
                if (connectivity == 8) {
                    if (x > 0) {
                        const std::uint32_t ul = labels[idx - static_cast<std::size_t>(width) - 1];
                        if (ul != 0) {
                            neighbors[n_cnt++] = ul;
                        }
                    }
                    if (x + 1 < width) {
                        const std::uint32_t ur = labels[idx - static_cast<std::size_t>(width) + 1];
                        if (ur != 0) {
                            neighbors[n_cnt++] = ur;
                        }
                    }
                }
            }
            if (x > 0) {
                const std::uint32_t left = labels[idx - 1];
                if (left != 0) {
                    neighbors[n_cnt++] = left;
                }
            }

            if (n_cnt == 0) {
                labels[idx] = uf.make_set();
            } else {
                std::uint32_t root = neighbors[0];
                for (int k = 1; k < n_cnt; ++k) {
                    root = uf.unite(root, neighbors[k]);
                }
                labels[idx] = root;
            }
        }
    }

    // Pass 2: Fused resolve + geometry stats accumulation.
    struct RawStats {
        std::int64_t area = 0;
        std::uint64_t sum_x = 0;
        std::uint64_t sum_y = 0;
        int min_x = std::numeric_limits<int>::max();
        int max_x = -1;
        int min_y = std::numeric_limits<int>::max();
        int max_y = -1;
        std::int64_t perimeter = 0;
    };

    std::vector<std::uint32_t> root_to_compact;
    std::vector<RawStats> stats;

    // Count upper bound via scanning labels.
    std::uint32_t highest = 0;
    for (std::uint32_t lbl : labels) {
        if (lbl > highest) {
            highest = lbl;
        }
    }
    if (highest == 0) {
        return out;
    }

    root_to_compact.assign(static_cast<std::size_t>(highest) + 1U, 0U);
    std::vector<std::uint32_t> resolved_lbl(static_cast<std::size_t>(highest) + 1U, 0U);
    for (std::uint32_t l = 1; l <= highest; ++l) {
        resolved_lbl[l] = uf.find(l);
    }

    for (int y = 0; y < height; ++y) {
        const std::size_t row_off = static_cast<std::size_t>(y) * static_cast<std::size_t>(width);
        for (int x = 0; x < width; ++x) {
            const std::size_t idx = row_off + static_cast<std::size_t>(x);
            const std::uint32_t lbl = labels[idx];
            if (lbl == 0) {
                continue;
            }
            const std::uint32_t root = resolved_lbl[lbl];
            std::uint32_t cid = root_to_compact[root];
            if (cid == 0) {
                stats.emplace_back();
                cid = static_cast<std::uint32_t>(stats.size());
                root_to_compact[root] = cid;
            }
            labels[idx] = cid;

            RawStats& st = stats[cid - 1];
            ++st.area;
            st.sum_x += static_cast<std::uint64_t>(x);
            st.sum_y += static_cast<std::uint64_t>(y);
            if (x < st.min_x) st.min_x = x;
            if (x > st.max_x) st.max_x = x;
            if (y < st.min_y) st.min_y = y;
            if (y > st.max_y) st.max_y = y;

            std::int64_t exposed = 0;
            if (y == 0 || mask[idx - static_cast<std::size_t>(width)] == 0) ++exposed;
            if (y + 1 == height || mask[idx + static_cast<std::size_t>(width)] == 0) ++exposed;
            if (x == 0 || mask[idx - 1] == 0) ++exposed;
            if (x + 1 == width || mask[idx + 1] == 0) ++exposed;
            st.perimeter += exposed;
        }
    }

    std::vector<std::uint8_t> keep_cid(stats.size() + 1U, 0U);
    out.components.reserve(stats.size());
    for (std::size_t i = 0; i < stats.size(); ++i) {
        const RawStats& st = stats[i];
        if (st.area >= min_area) {
            keep_cid[i + 1U] = 1U;
            ComponentStats comp;
            comp.area = st.area;
            comp.centroid_x = static_cast<double>(st.sum_x) / static_cast<double>(st.area);
            comp.centroid_y = static_cast<double>(st.sum_y) / static_cast<double>(st.area);
            comp.bbox_x0 = st.min_x;
            comp.bbox_y0 = st.min_y;
            comp.bbox_x1 = st.max_x + 1;
            comp.bbox_y1 = st.max_y + 1;
            comp.perimeter = st.perimeter;
            out.components.push_back(comp);
        }
    }

    std::sort(
        out.components.begin(),
        out.components.end(),
        [](const ComponentStats& a, const ComponentStats& b) {
            if (a.area != b.area) return a.area > b.area;
            if (a.bbox_y0 != b.bbox_y0) return a.bbox_y0 < b.bbox_y0;
            return a.bbox_x0 < b.bbox_x0;
        });

    for (std::size_t idx = 0; idx < total; ++idx) {
        const std::uint32_t cid = labels[idx];
        if (cid != 0 && keep_cid[cid]) {
            out.filtered_mask[idx] = 1U;
        }
    }

    return out;
}

std::vector<std::int32_t> som_greedy_layout_impl(
    const double* boxes,
    const std::int32_t* tag_sizes,
    std::size_t n,
    int image_width,
    int image_height) {
    if (image_width <= 0 || image_height <= 0) {
        throw std::invalid_argument("image_width and image_height must be positive.");
    }
    std::vector<std::int32_t> result(n * 4, 0);
    if (n == 0) {
        return result;
    }
    validate_finite(boxes, n * 4, "boxes");
    for (std::size_t i = 0; i < n * 2; ++i) {
        if (tag_sizes[i] < 0) {
            throw std::invalid_argument("tag_sizes must be non-negative.");
        }
    }

    std::vector<TagRect> placed;
    placed.reserve(n);

    for (std::size_t idx = 0; idx < n; ++idx) {
        const double* b = boxes + idx * 4;
        const int bw = tag_sizes[idx * 2];
        const int bh = tag_sizes[idx * 2 + 1];

        const int x0 = clamp_round_int(b[0], 0, image_width - 1);
        const int y0 = clamp_round_int(b[1], 0, image_height - 1);
        const int x1 = clamp_round_int(b[2], x0 + 1, image_width);
        const int y1 = clamp_round_int(b[3], y0 + 1, image_height);

        const int center_x = std::max(0, (x0 + x1 - bw) / 2);
        const int center_y = std::max(0, (y0 + y1 - bh) / 2);

        std::array<std::pair<int, int>, 21> candidates{{
            {x0, y0 - bh},
            {x0, y0},
            {x1 - bw, y0 - bh},
            {x0, y1},
            {x1 - bw, y1},
            {x1 - bw, y0},
            {x0, y1 - bh},
            {x1 - bw, y1 - bh},
            {center_x, center_y},
            {x0 + 1 * (bw + 2), std::max(0, y0 - bh)},
            {x0, y0 + 1 * (bh + 2)},
            {x0, std::max(0, y0 - 2 * (bh + 2))},
            {x0 + 2 * (bw + 2), std::max(0, y0 - bh)},
            {x0, y0 + 2 * (bh + 2)},
            {x0, std::max(0, y0 - 3 * (bh + 2))},
            {x0 + 3 * (bw + 2), std::max(0, y0 - bh)},
            {x0, y0 + 3 * (bh + 2)},
            {x0, std::max(0, y0 - 4 * (bh + 2))},
            {x0 + 4 * (bw + 2), std::max(0, y0 - bh)},
            {x0, y0 + 4 * (bh + 2)},
            {x0, std::max(0, y0 - 5 * (bh + 2))},
        }};

        TagRect best_rect{0, 0, bw, bh};
        double best_cost = std::numeric_limits<double>::infinity();

        for (const auto& [cand_x, cand_y] : candidates) {
            const int cx0 = std::max(0, std::min(image_width - bw, cand_x));
            const int cy0 = std::max(0, std::min(image_height - bh, cand_y));
            const TagRect rect{cx0, cy0, cx0 + bw, cy0 + bh};

            std::int64_t overlap = 0;
            for (const TagRect& prev : placed) {
                overlap += rect_overlap_area(rect, prev);
            }
            const int dist = std::abs(cx0 - x0) + std::abs(cy0 - y0);
            const double cost = static_cast<double>(overlap) * 100.0 + static_cast<double>(dist) * 0.05;
            if (cost < best_cost) {
                best_cost = cost;
                best_rect = rect;
                if (overlap == 0 && dist <= bh + 2) {
                    break;
                }
            }
        }

        placed.push_back(best_rect);
        result[idx * 4 + 0] = best_rect.x0;
        result[idx * 4 + 1] = best_rect.y0;
        result[idx * 4 + 2] = best_rect.x1;
        result[idx * 4 + 3] = best_rect.y1;
    }

    return result;
}

}  // namespace vision_sleuth::ops

PYBIND11_MODULE(_cpp_ops, m) {
    m.doc() = "VisionSleuth C++20 geometry and annotation acceleration kernels.";

    m.def(
        "nms",
        [](py::array_t<double, py::array::c_style | py::array::forcecast> boxes,
           py::array_t<double, py::array::c_style | py::array::forcecast> scores,
           double iou_threshold) {
            if (boxes.ndim() != 2 || boxes.shape(1) != 4) {
                throw std::invalid_argument("boxes must have shape (N, 4).");
            }
            if (scores.ndim() != 1 || scores.shape(0) != boxes.shape(0)) {
                throw std::invalid_argument("scores must have shape (N,) matching boxes.");
            }
            const auto n = static_cast<std::size_t>(boxes.shape(0));
            const double* boxes_ptr = boxes.data();
            const double* scores_ptr = scores.data();
            std::vector<std::int64_t> keep;
            {
                py::gil_scoped_release release;
                keep = vision_sleuth::ops::nms_impl(boxes_ptr, scores_ptr, n, iou_threshold);
            }
            py::array_t<std::int64_t> out(static_cast<py::ssize_t>(keep.size()));
            if (!keep.empty()) {
                std::copy(keep.begin(), keep.end(), out.mutable_data());
            }
            return out;
        },
        py::arg("boxes"),
        py::arg("scores"),
        py::arg("iou_threshold") = 0.5);

    m.def(
        "soft_nms",
        [](py::array_t<double, py::array::c_style | py::array::forcecast> boxes,
           py::array_t<double, py::array::c_style | py::array::forcecast> scores,
           double sigma,
           double iou_threshold,
           double score_threshold,
           const std::string& method) {
            if (boxes.ndim() != 2 || boxes.shape(1) != 4) {
                throw std::invalid_argument("boxes must have shape (N, 4).");
            }
            if (scores.ndim() != 1 || scores.shape(0) != boxes.shape(0)) {
                throw std::invalid_argument("scores must have shape (N,) matching boxes.");
            }
            const auto n = static_cast<std::size_t>(boxes.shape(0));
            const double* boxes_ptr = boxes.data();
            const double* scores_ptr = scores.data();
            std::vector<std::int64_t> indices;
            std::vector<double> updated_scores;
            {
                py::gil_scoped_release release;
                auto res = vision_sleuth::ops::soft_nms_impl(
                    boxes_ptr, scores_ptr, n, sigma, iou_threshold, score_threshold, method);
                indices = std::move(res.first);
                updated_scores = std::move(res.second);
            }
            py::array_t<std::int64_t> idx_arr(static_cast<py::ssize_t>(indices.size()));
            py::array_t<double> score_arr(static_cast<py::ssize_t>(updated_scores.size()));
            if (!indices.empty()) {
                std::copy(indices.begin(), indices.end(), idx_arr.mutable_data());
                std::copy(updated_scores.begin(), updated_scores.end(), score_arr.mutable_data());
            }
            return py::make_tuple(idx_arr, score_arr);
        },
        py::arg("boxes"),
        py::arg("scores"),
        py::arg("sigma") = 0.5,
        py::arg("iou_threshold") = 0.3,
        py::arg("score_threshold") = 0.001,
        py::arg("method") = "gaussian");

    m.def(
        "mask_connected_components",
        [](py::array_t<std::uint8_t, py::array::c_style | py::array::forcecast> mask,
           std::int64_t min_area,
           int connectivity) {
            if (mask.ndim() != 2) {
                throw std::invalid_argument("mask must be a 2D uint8 array (H, W).");
            }
            const int height = static_cast<int>(mask.shape(0));
            const int width = static_cast<int>(mask.shape(1));
            const std::uint8_t* mask_ptr = mask.data();
            vision_sleuth::ops::ConnectedComponentsResult res;
            {
                py::gil_scoped_release release;
                res = vision_sleuth::ops::mask_connected_components_impl(
                    mask_ptr, height, width, min_area, connectivity);
            }

            py::array_t<std::uint8_t> filtered({height, width});
            if (!res.filtered_mask.empty()) {
                std::copy(res.filtered_mask.begin(), res.filtered_mask.end(), filtered.mutable_data());
            }

            py::list components;
            for (const auto& comp : res.components) {
                py::dict item;
                item["area"] = comp.area;
                py::list centroid;
                centroid.append(comp.centroid_x);
                centroid.append(comp.centroid_y);
                item["centroid"] = centroid;
                py::list bbox;
                bbox.append(comp.bbox_x0);
                bbox.append(comp.bbox_y0);
                bbox.append(comp.bbox_x1);
                bbox.append(comp.bbox_y1);
                item["bbox"] = bbox;
                item["perimeter"] = comp.perimeter;
                components.append(item);
            }

            py::dict payload;
            payload["filtered_mask"] = filtered;
            payload["components"] = components;
            return payload;
        },
        py::arg("mask"),
        py::arg("min_area") = 1,
        py::arg("connectivity") = 8);

    m.def(
        "som_greedy_layout",
        [](py::array_t<double, py::array::c_style | py::array::forcecast> boxes,
           py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> tag_sizes,
           int image_width,
           int image_height) {
            if (boxes.ndim() != 2 || boxes.shape(1) != 4) {
                throw std::invalid_argument("boxes must have shape (N, 4).");
            }
            if (tag_sizes.ndim() != 2 || tag_sizes.shape(1) != 2 || tag_sizes.shape(0) != boxes.shape(0)) {
                throw std::invalid_argument("tag_sizes must have shape (N, 2) matching boxes.");
            }
            const auto n = static_cast<std::size_t>(boxes.shape(0));
            const double* boxes_ptr = boxes.data();
            const std::int32_t* tag_ptr = tag_sizes.data();
            std::vector<std::int32_t> rects;
            {
                py::gil_scoped_release release;
                rects = vision_sleuth::ops::som_greedy_layout_impl(
                    boxes_ptr, tag_ptr, n, image_width, image_height);
            }
            py::array_t<std::int32_t> out({static_cast<py::ssize_t>(n), static_cast<py::ssize_t>(4)});
            if (!rects.empty()) {
                std::copy(rects.begin(), rects.end(), out.mutable_data());
            }
            return out;
        },
        py::arg("boxes"),
        py::arg("tag_sizes"),
        py::arg("image_width"),
        py::arg("image_height"));
}
