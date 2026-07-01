// GoatPose Benchmark — 后处理实现（pose only, 9路输出）

#include "postprocess.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include <algorithm>

namespace goatpose {

// ======================== 静态配置（由 init() 设置） ========================
static float g_nms_thresh   = 0.5f;
static float g_box_thresh   = 0.4f;
static int   g_class_num    = 1;
static int   g_kpt_num      = 19;
static int   g_model_w      = 640;
static int   g_model_h      = 640;
static int   g_head_num     = 3;
static int   g_strides[3]   = {8, 16, 32};
static int   g_map_size[3][2] = {{80, 80}, {40, 40}, {20, 20}};
static bool  g_inited       = false;

void init(float nms_thresh, float box_thresh, int class_num, int keypoint_num, int model_w, int model_h) {
    g_nms_thresh  = nms_thresh;
    g_box_thresh  = box_thresh;
    g_class_num   = class_num;
    g_kpt_num     = keypoint_num;
    g_model_w     = model_w;
    g_model_h     = model_h;
    g_inited      = true;
    printf("[POSTPROCESS] init: nms=%.2f box=%.2f class=%d kpt=%d model=%dx%d\n",
           nms_thresh, box_thresh, class_num, keypoint_num, model_w, model_h);
}

// ======================== 数学工具函数 ========================
#define ZQ_MAX(a, b) ((a) > (b) ? (a) : (b))
#define ZQ_MIN(a, b) ((a) < (b) ? (a) : (b))

static inline float fast_exp(float x) {
    union { uint32_t i; float f; } v;
    v.i = (uint32_t)(12102203.1616540672f * x + 1064807160.56887296f);
    return v.f;
}

static inline float sigmoid(float x) {
    return 1.0f / (1.0f + fast_exp(-x));
}

static inline float deqnt(int8_t qnt, int zp, float scale) {
    return ((float)qnt - (float)zp) * scale;
}

static inline float iou(float x1, float y1, float X1, float Y1,
                         float x2, float y2, float X2, float Y2) {
    float ix = ZQ_MAX(x1, x2), iy = ZQ_MAX(y1, y2);
    float iX = ZQ_MIN(X1, X2), iY = ZQ_MIN(Y1, Y2);
    float iw = (iX - ix) > 0 ? (iX - ix) : 0;
    float ih = (iY - iy) > 0 ? (iY - iy) : 0;
    float inter = iw * ih;
    float area1 = (X1 - x1) * (Y1 - y1);
    float area2 = (X2 - x2) * (Y2 - y2);
    return inter / (area1 + area2 - inter);
}

// ======================== Meshgrid 生成 ========================
static std::vector<float> build_meshgrid() {
    std::vector<float> grid;
    for (int idx = 0; idx < g_head_num; idx++) {
        for (int h = 0; h < g_map_size[idx][0]; h++) {
            for (int w = 0; w < g_map_size[idx][1]; w++) {
                grid.push_back((float)w + 0.5f);
                grid.push_back((float)h + 0.5f);
            }
        }
    }
    return grid;
}

// ======================== 主后处理 ========================
void process(int8_t **outputs, const std::vector<int> &out_zps,
             const std::vector<float> &out_scales, bool is_float,
             std::vector<DetectionResult> &results) {
    if (!g_inited) {
        fprintf(stderr, "[ERROR] postprocess not initialized! call goatpose::init() first.\n");
        return;
    }
    results.clear();

    static auto meshgrid = build_meshgrid();
    int grid_idx = -2;

    std::vector<DetectRect> candidates;

    for (int idx = 0; idx < g_head_num; idx++) {
        // 9 路输出布局: [reg0,cls0, reg1,cls1, reg2,cls2, pose0,pose1,pose2]
        int8_t *reg  = outputs[idx * 2 + 0];
        int8_t *cls  = outputs[idx * 2 + 1];
        int8_t *pose = outputs[idx + g_head_num * 2];

        int   zp_reg  = out_zps[idx * 2 + 0];
        int   zp_cls  = out_zps[idx * 2 + 1];
        int   zp_pose = out_zps[idx + g_head_num * 2];

        float sc_reg  = out_scales[idx * 2 + 0];
        float sc_cls  = out_scales[idx * 2 + 1];
        float sc_pose = out_scales[idx + g_head_num * 2];

        int H = g_map_size[idx][0];
        int W = g_map_size[idx][1];
        int stride = g_strides[idx];
        int area = H * W;

        for (int h = 0; h < H; h++) {
            for (int w = 0; w < W; w++) {
                grid_idx += 2;

                // ---- 分类置信度 ----
                float cls_max = 0;
                int   cls_id  = 0;
                for (int cl = 0; cl < g_class_num; cl++) {
                    float val;
                    if (is_float) {
                        val = sigmoid(((float *)cls)[cl * area + h * W + w]);
                    } else {
                        val = sigmoid(deqnt(cls[cl * area + h * W + w], zp_cls, sc_cls));
                    }
                    if (val > cls_max) { cls_max = val; cls_id = cl; }
                }

                if (cls_max <= g_box_thresh) continue;

                // ---- Bbox 解码 ----
                float bx, by, bX, bY;
                if (is_float) {
                    float *freg = (float *)reg;
                    bx = (meshgrid[grid_idx + 0] - freg[0 * area + h * W + w]) * stride;
                    by = (meshgrid[grid_idx + 1] - freg[1 * area + h * W + w]) * stride;
                    bX = (meshgrid[grid_idx + 0] + freg[2 * area + h * W + w]) * stride;
                    bY = (meshgrid[grid_idx + 1] + freg[3 * area + h * W + w]) * stride;
                } else {
                    bx = (meshgrid[grid_idx + 0] - deqnt(reg[0 * area + h * W + w], zp_reg, sc_reg)) * stride;
                    by = (meshgrid[grid_idx + 1] - deqnt(reg[1 * area + h * W + w], zp_reg, sc_reg)) * stride;
                    bX = (meshgrid[grid_idx + 0] + deqnt(reg[2 * area + h * W + w], zp_reg, sc_reg)) * stride;
                    bY = (meshgrid[grid_idx + 1] + deqnt(reg[3 * area + h * W + w], zp_reg, sc_reg)) * stride;
                }

                bx = bx > 0 ? bx : 0; by = by > 0 ? by : 0;
                bX = bX < g_model_w ? bX : g_model_w;
                bY = bY < g_model_h ? bY : g_model_h;

                if (bx >= bX || by >= bY) continue;

                // ---- 关键点解码 ----
                DetectRect det;
                det.xmin = bx / g_model_w;
                det.ymin = by / g_model_h;
                det.xmax = bX / g_model_w;
                det.ymax = bY / g_model_h;
                det.classId = cls_id;
                det.score   = cls_max;

                for (int k = 0; k < g_kpt_num; k++) {
                    KeyPoint kp;
                    kp.id = k;
                    if (is_float) {
                        float *fpose = (float *)pose;
                        kp.x = (fpose[(k * 3 + 0) * area + h * W + w] * 2.0f +
                                (meshgrid[grid_idx + 0] - 0.5f)) * stride / g_model_w;
                        kp.y = (fpose[(k * 3 + 1) * area + h * W + w] * 2.0f +
                                (meshgrid[grid_idx + 1] - 0.5f)) * stride / g_model_h;
                        kp.score = sigmoid(fpose[(k * 3 + 2) * area + h * W + w]);
                    } else {
                        kp.x = (deqnt(pose[(k * 3 + 0) * area + h * W + w], zp_pose, sc_pose) * 2.0f +
                                (meshgrid[grid_idx + 0] - 0.5f)) * stride / g_model_w;
                        kp.y = (deqnt(pose[(k * 3 + 1) * area + h * W + w], zp_pose, sc_pose) * 2.0f +
                                (meshgrid[grid_idx + 1] - 0.5f)) * stride / g_model_h;
                        kp.score = sigmoid(deqnt(pose[(k * 3 + 2) * area + h * W + w], zp_pose, sc_pose));
                    }
                    det.keyPoints.push_back(kp);
                }
                candidates.push_back(det);
            }
        }
    }

    // ---- NMS (按置信度排序) ----
    std::sort(candidates.begin(), candidates.end(),
              [](const DetectRect &a, const DetectRect &b) { return a.score > b.score; });

    for (size_t i = 0; i < candidates.size(); i++) {
        if (candidates[i].classId == -1) continue;
        DetectionResult r;
        r.class_id   = candidates[i].classId;
        r.confidence = candidates[i].score;
        r.xmin = candidates[i].xmin; r.ymin = candidates[i].ymin;
        r.xmax = candidates[i].xmax; r.ymax = candidates[i].ymax;
        r.keypoints  = candidates[i].keyPoints;
        results.push_back(r);

        for (size_t j = i + 1; j < candidates.size(); j++) {
            if (candidates[j].classId == -1) continue;
            float ov = iou(candidates[i].xmin, candidates[i].ymin,
                           candidates[i].xmax, candidates[i].ymax,
                           candidates[j].xmin, candidates[j].ymin,
                           candidates[j].xmax, candidates[j].ymax);
            if (ov > g_nms_thresh) {
                candidates[j].classId = -1;
            }
        }
    }
}

// ======================== 坐标还原 ========================
void restore_coords(std::vector<DetectionResult> &results,
                    int img_w, int img_h, float lb_scale, bool lb_hor, int lb_pad) {
    for (auto &r : results) {
        // 归一化坐标 → letterbox 像素坐标
        float bx = r.xmin * g_model_w;
        float by = r.ymin * g_model_h;
        float bX = r.xmax * g_model_w;
        float bY = r.ymax * g_model_h;

        // 去除 padding
        if (lb_hor) {
            bx -= lb_pad; bX -= lb_pad;
        } else {
            by -= lb_pad; bY -= lb_pad;
        }

        // 缩放还原
        float inv_scale = 1.0f / lb_scale;
        bx *= inv_scale; by *= inv_scale;
        bX *= inv_scale; bY *= inv_scale;

        // clamp
        r.xmin = bx > 0 ? bx : 0;           r.xmin = r.xmin < img_w ? r.xmin : img_w;
        r.ymin = by > 0 ? by : 0;           r.ymin = r.ymin < img_h ? r.ymin : img_h;
        r.xmax = bX > 0 ? bX : 0;           r.xmax = r.xmax < img_w ? r.xmax : img_w;
        r.ymax = bY > 0 ? bY : 0;           r.ymax = r.ymax < img_h ? r.ymax : img_h;

        for (auto &kp : r.keypoints) {
            float kx = kp.x * g_model_w;
            float ky = kp.y * g_model_h;
            if (lb_hor) kx -= lb_pad; else ky -= lb_pad;
            kx *= inv_scale; ky *= inv_scale;
            kp.x = kx > 0 ? kx : 0;         kp.x = kp.x < img_w ? kp.x : img_w;
            kp.y = ky > 0 ? ky : 0;         kp.y = kp.y < img_h ? kp.y : img_h;
        }
    }
}

} // namespace goatpose
