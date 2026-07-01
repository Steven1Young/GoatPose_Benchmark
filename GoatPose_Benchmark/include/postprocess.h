// GoatPose Benchmark — 后处理（pose only，无画图，无显示）
// 支持 9 路输出模型（DFL→1×1 Conv 改造版）

#ifndef GOATPOSE_POSTPROCESS_H
#define GOATPOSE_POSTPROCESS_H

#include <vector>
#include <string>
#include "types.h"

namespace goatpose {

/**
 * @brief 初始化后处理参数（在推理前调用一次）
 * @param nms_thresh      NMS IOU 阈值
 * @param box_thresh      置信度阈值
 * @param class_num       类别数（山羊=1）
 * @param keypoint_num    关键点数（19）
 * @param model_w, model_h 模型输入尺寸（如 640×640）
 */
void init(float nms_thresh, float box_thresh, int class_num, int keypoint_num, int model_w, int model_h);

/**
 * @brief 后处理主函数：9 路输出 → 检测结果
 * @param outputs      NPU 输出的 9 个张量（raw data pointer）
 * @param out_zps      各输出的 zero point
 * @param out_scales   各输出的 scale
 * @param is_float     是否浮点输出（FP16 模式为 true）
 * @param results      输出的检测结果（归一化坐标 + 关键点）
 */
void process(int8_t **outputs, const std::vector<int> &out_zps,
             const std::vector<float> &out_scales, bool is_float,
             std::vector<DetectionResult> &results);

/**
 * @brief 将归一化坐标还原到原始图像坐标
 * @param results      后处理结果（会被原地修改）
 * @param img_w, img_h 原始图像宽高
 * @param lb_info       letterbox 信息
 */
void restore_coords(std::vector<DetectionResult> &results,
                    int img_w, int img_h, float lb_scale, bool lb_hor, int lb_pad);

} // namespace goatpose

#endif // GOATPOSE_POSTPROCESS_H
