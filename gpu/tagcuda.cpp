// tagcuda: T265 fisheye image -> rectified pinhole image -> AprilTag 36h11 corners, all on the GPU.
//
//   host image --upload--> NPP remap (the fisheye -> pinhole tables) --> grey to RGB --> NVIDIA cuAprilTags
//
// cuAprilTags finds and decodes the tags, but its corners are only good to 1-2 px, which is centimetres of
// distance at 1 m. So the corners are then refined on the CPU (refine_edges below, well under a millisecond).
//
// Built into libtagcuda.so by gpu/build.sh and loaded by scripts/tag_detector_node.py with ctypes, so the
// interface is plain C. One detector must not be used from two threads at the same time.
#include <cuda_runtime.h>
#include <npp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cuAprilTags.h"

namespace {

const int kMaxTags = 32;

struct Detector {
    int in_w = 0, in_h = 0, out_w = 0, out_h = 0;
    Npp8u *src = nullptr, *rect = nullptr, *rgb = nullptr;     // device images
    int src_step = 0, rect_step = 0, rgb_step = 0;             // bytes per row
    Npp32f *map_x = nullptr, *map_y = nullptr;                 // device remap tables, out_h x out_w
    int map_x_step = 0, map_y_step = 0;
    cuAprilTagsHandle tags = nullptr;
    std::vector<uint8_t> host_rect;                            // rectified image on the host, out_h x out_w
};

void set_error(char* err, int err_len, const char* format, ...) {
    if (err == nullptr || err_len <= 0) return;
    va_list args;
    va_start(args, format);
    vsnprintf(err, err_len, format, args);
    va_end(args);
}

double ms_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// Grey value at a fractional pixel position (bilinear, clamped to the image).
inline double sample(const uint8_t* img, int w, int h, double x, double y) {
    x = std::min(std::max(x, 0.0), w - 1.0);
    y = std::min(std::max(y, 0.0), h - 1.0);
    const int x0 = (int)x, y0 = (int)y, x1 = std::min(x0 + 1, w - 1), y1 = std::min(y0 + 1, h - 1);
    const double fx = x - x0, fy = y - y0;
    const uint8_t *r0 = img + (size_t)y0 * w, *r1 = img + (size_t)y1 * w;
    return (r0[x0] * (1 - fx) + r0[x1] * fx) * (1 - fy) + (r1[x0] * (1 - fx) + r1[x1] * fx) * fy;
}

// Accurate corners of a tag from rough ones (within about 2 px): a straight line is fitted to each outer edge
// of the black square and neighbouring lines are intersected. c: 4 corners in order around the square, replaced
// by the result. Returns false, leaving c unchanged, if an edge cannot be found.
bool refine_edges(const uint8_t* img, int w, int h, double c[4][2]) {
    const int kMaxSamples = 64, kMaxSteps = 40;
    double cur[4][2];
    std::memcpy(cur, c, sizeof(cur));
    for (int iter = 0; iter < 3; ++iter) {
        double d[4][2], length[4], centre[2] = {0, 0}, mean_length = 0, max_length = 0;
        for (int k = 0; k < 4; ++k) {
            d[k][0] = cur[(k + 1) % 4][0] - cur[k][0];
            d[k][1] = cur[(k + 1) % 4][1] - cur[k][1];
            length[k] = std::hypot(d[k][0], d[k][1]);
            if (length[k] < 6) return false;
            mean_length += length[k] / 4;
            max_length = std::max(max_length, length[k]);
            centre[0] += cur[k][0] / 4;
            centre[1] += cur[k][1] / 4;
        }
        const double cell = mean_length / 8;      // one tag cell, px
        // how far from the current edge to look; the black border is one cell wide
        const double reach = iter == 0 ? std::min(std::max(2.0, 1.2 * cell), 8.0)
                                       : std::min(std::max(1.5, 0.6 * cell), 4.0);
        const int steps = std::min((int)std::floor(2 * reach / 0.5 + 1e-6) + 1, kMaxSteps);
        const int samples = (int)std::min(std::max(6.0, max_length), (double)kMaxSamples);

        double line_point[4][2], line_dir[4][2];
        for (int k = 0; k < 4; ++k) {
            double normal[2] = {-d[k][1] / length[k], d[k][0] / length[k]};
            const double mid[2] = {cur[k][0] + d[k][0] / 2, cur[k][1] + d[k][1] / 2};
            if ((mid[0] - centre[0]) * normal[0] + (mid[1] - centre[1]) * normal[1] < 0) {
                normal[0] = -normal[0];           // pointing out of the tag
                normal[1] = -normal[1];
            }
            double px[kMaxSamples], py[kMaxSamples], strength[kMaxSamples];
            for (int j = 0; j < samples; ++j) {
                const double t = 0.12 + 0.76 * j / (samples - 1);           // the corners themselves are left out
                const double bx = cur[k][0] + t * d[k][0], by = cur[k][1] + t * d[k][1];
                // The outer edge goes from black to white outwards; edges of the code inside go the other way.
                double sum = 0, moment = 0, previous = 0;
                for (int i = 0; i < steps; ++i) {
                    const double offset = -reach + 0.5 * i;
                    const double value = sample(img, w, h, bx + offset * normal[0], by + offset * normal[1]);
                    if (i > 0 && value > previous) {
                        const double weight = (value - previous) * (value - previous);
                        sum += weight;
                        moment += weight * (offset - 0.25);
                    }
                    previous = value;
                }
                const double pos = moment / std::max(sum, 1e-9);
                px[j] = bx + pos * normal[0];
                py[j] = by + pos * normal[1];
                strength[j] = sum;
            }
            double sorted[kMaxSamples];
            std::copy(strength, strength + samples, sorted);
            std::sort(sorted, sorted + samples);
            const double median = samples % 2 ? sorted[samples / 2] : (sorted[samples / 2 - 1] + sorted[samples / 2]) / 2;
            // weighted line through the edge points: their mean and the main direction of their scatter
            double wsum = 0, mx = 0, my = 0;
            int used = 0;
            for (int j = 0; j < samples; ++j) {
                strength[j] = strength[j] > 0.2 * median ? std::sqrt(strength[j]) : 0.0;
                used += strength[j] > 0;
                wsum += strength[j];
                mx += strength[j] * px[j];
                my += strength[j] * py[j];
            }
            if (used < 4) return false;
            mx /= wsum;
            my /= wsum;
            double sxx = 0, syy = 0, sxy = 0;
            for (int j = 0; j < samples; ++j) {
                const double rx = (px[j] - mx) * strength[j], ry = (py[j] - my) * strength[j];
                sxx += rx * rx;
                syy += ry * ry;
                sxy += rx * ry;
            }
            const double angle = 0.5 * std::atan2(2 * sxy, sxx - syy);
            line_point[k][0] = mx;
            line_point[k][1] = my;
            line_dir[k][0] = std::cos(angle);
            line_dir[k][1] = std::sin(angle);
        }
        double next[4][2];
        for (int k = 0; k < 4; ++k) {             // corner k: where edge k-1 meets edge k
            const double *m1 = line_point[(k + 3) % 4], *d1 = line_dir[(k + 3) % 4];
            const double *m2 = line_point[k], *d2 = line_dir[k];
            const double det = d2[0] * d1[1] - d1[0] * d2[1];
            if (std::fabs(det) < 1e-6) return false;
            const double bx = m2[0] - m1[0], by = m2[1] - m1[1];
            const double along = (d2[0] * by - bx * d2[1]) / det;
            next[k][0] = m1[0] + along * d1[0];
            next[k][1] = m1[1] + along * d1[1];
            if (!std::isfinite(next[k][0]) || !std::isfinite(next[k][1]) ||
                std::fabs(next[k][0] - cur[k][0]) > reach + 2 || std::fabs(next[k][1] - cur[k][1]) > reach + 2)
                return false;
        }
        std::memcpy(cur, next, sizeof(cur));
    }
    std::memcpy(c, cur, sizeof(cur));
    return true;
}

void release(Detector* d) {
    if (d == nullptr) return;
    if (d->tags != nullptr) cuAprilTagsDestroy(d->tags);
    for (void* p : {(void*)d->src, (void*)d->rect, (void*)d->rgb, (void*)d->map_x, (void*)d->map_y})
        if (p != nullptr) nppiFree(p);
    delete d;
}

}  // namespace

extern "C" {

struct TagCudaTag {
    int32_t id;
    int32_t hamming;        // number of wrong bits in the decoded code
    int32_t refined;        // 1: corners are the refined ones; 0: refining failed, corners = rough
    float corners[8];       // x0 y0 ... x3 y3, pixels of the rectified image, in cuAprilTags' order
    float rough[8];         // the same corners as cuAprilTags gave them, good to 1-2 px
};

// map_x / map_y: out_h x out_w float32 tables, the source pixel of every rectified pixel (as for cv2.remap).
// fx, fy, cx, cy, tag_size: pinhole model of the rectified image and the tag edge; cuAprilTags wants them for
// its own pose, which the node does not use. Returns nullptr and fills err on failure.
void* tagcuda_create(int in_w, int in_h, int out_w, int out_h, const float* map_x, const float* map_y,
                     int tile_size, float fx, float fy, float cx, float cy, float tag_size,
                     char* err, int err_len) {
    if (in_w <= 0 || in_h <= 0 || out_w <= 0 || out_h <= 0 || out_w > 65535 || out_h > 65535 ||
        map_x == nullptr || map_y == nullptr) {
        set_error(err, err_len, "invalid image size or missing remap tables");
        return nullptr;
    }
    Detector* d = new Detector();
    d->in_w = in_w; d->in_h = in_h; d->out_w = out_w; d->out_h = out_h;
    d->host_rect.resize((size_t)out_w * out_h);
    d->src = nppiMalloc_8u_C1(in_w, in_h, &d->src_step);
    d->rect = nppiMalloc_8u_C1(out_w, out_h, &d->rect_step);
    d->rgb = nppiMalloc_8u_C3(out_w, out_h, &d->rgb_step);
    d->map_x = nppiMalloc_32f_C1(out_w, out_h, &d->map_x_step);
    d->map_y = nppiMalloc_32f_C1(out_w, out_h, &d->map_y_step);
    if (!d->src || !d->rect || !d->rgb || !d->map_x || !d->map_y) {
        set_error(err, err_len, "out of GPU memory");
        release(d);
        return nullptr;
    }
    const size_t row = (size_t)out_w * sizeof(float);
    cudaError_t e = cudaMemcpy2D(d->map_x, d->map_x_step, map_x, row, row, out_h, cudaMemcpyHostToDevice);
    if (e == cudaSuccess) e = cudaMemcpy2D(d->map_y, d->map_y_step, map_y, row, row, out_h, cudaMemcpyHostToDevice);
    // remap leaves pixels that fall outside the fisheye image untouched: make them black once
    if (e == cudaSuccess) e = cudaMemset2D(d->rect, d->rect_step, 0, out_w, out_h);
    if (e != cudaSuccess) {
        set_error(err, err_len, "CUDA: %s", cudaGetErrorString(e));
        release(d);
        return nullptr;
    }
    const cuAprilTagsCameraIntrinsics_t cam = {fx, fy, cx, cy};
    const int rc = nvCreateAprilTagsDetector(&d->tags, out_w, out_h, tile_size, NVAT_TAG36H11, &cam, tag_size);
    if (rc != 0) {
        d->tags = nullptr;
        set_error(err, err_len, "nvCreateAprilTagsDetector failed with code %d", rc);
        release(d);
        return nullptr;
    }
    return d;
}

// image: in_h rows of in_w grey bytes, `stride` bytes apart. Writes up to max_tags tags to out.
// rect_out (may be null): receives the rectified image, out_h x out_w bytes without padding.
// ms (may be null): receives 4 times in ms: upload, rectify, detect, download + refine.
// Returns the number of tags found (it can be more than max_tags), or a negative number on error.
int tagcuda_detect(void* handle, const uint8_t* image, int stride, TagCudaTag* out, int max_tags,
                   uint8_t* rect_out, double* ms) {
    Detector* d = static_cast<Detector*>(handle);
    if (d == nullptr || image == nullptr || stride < d->in_w || (out == nullptr && max_tags > 0)) return -1;

    auto t = std::chrono::steady_clock::now();
    if (cudaMemcpy2D(d->src, d->src_step, image, stride, d->in_w, d->in_h, cudaMemcpyHostToDevice) != cudaSuccess)
        return -2;
    if (ms != nullptr) { cudaDeviceSynchronize(); ms[0] = ms_since(t); t = std::chrono::steady_clock::now(); }

    const NppiSize in_size = {d->in_w, d->in_h};
    const NppiRect in_roi = {0, 0, d->in_w, d->in_h};
    const NppiSize out_size = {d->out_w, d->out_h};
    if (nppiRemap_8u_C1R(d->src, in_size, d->src_step, in_roi, d->map_x, d->map_x_step, d->map_y, d->map_y_step,
                         d->rect, d->rect_step, out_size, NPPI_INTER_LINEAR) < NPP_SUCCESS)
        return -3;
    if (nppiDup_8u_C1C3R(d->rect, d->rect_step, d->rgb, d->rgb_step, out_size) < NPP_SUCCESS) return -4;
    if (ms != nullptr) { cudaDeviceSynchronize(); ms[1] = ms_since(t); t = std::chrono::steady_clock::now(); }

    cuAprilTagsImageInput_t input;
    input.dev_ptr = reinterpret_cast<uchar3*>(d->rgb);
    input.pitch = (size_t)d->rgb_step;
    input.width = (uint16_t)d->out_w;
    input.height = (uint16_t)d->out_h;
    cuAprilTagsID_t found[kMaxTags];
    uint32_t count = 0;
    if (cuAprilTagsDetect(d->tags, &input, found, &count, kMaxTags, nullptr) != 0) return -5;
    if (ms != nullptr) { ms[2] = ms_since(t); t = std::chrono::steady_clock::now(); }

    if (count > 0 || rect_out != nullptr) {
        if (cudaMemcpy2D(d->host_rect.data(), d->out_w, d->rect, d->rect_step, d->out_w, d->out_h,
                         cudaMemcpyDeviceToHost) != cudaSuccess)
            return -6;
        if (rect_out != nullptr) std::memcpy(rect_out, d->host_rect.data(), d->host_rect.size());
    }
    for (uint32_t i = 0; i < count && (int)i < max_tags; ++i) {
        double c[4][2];
        for (int k = 0; k < 4; ++k) {
            c[k][0] = out[i].rough[2 * k] = found[i].corners[k].x;
            c[k][1] = out[i].rough[2 * k + 1] = found[i].corners[k].y;
        }
        out[i].id = found[i].id;
        out[i].hamming = found[i].hamming_error;
        out[i].refined = refine_edges(d->host_rect.data(), d->out_w, d->out_h, c) ? 1 : 0;
        for (int k = 0; k < 4; ++k) {
            out[i].corners[2 * k] = (float)c[k][0];
            out[i].corners[2 * k + 1] = (float)c[k][1];
        }
    }
    if (ms != nullptr) ms[3] = ms_since(t);
    return (int)count;
}

void tagcuda_destroy(void* handle) { release(static_cast<Detector*>(handle)); }

}  // extern "C"
