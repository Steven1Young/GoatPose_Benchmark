// GoatPose Benchmark — 预处理（纯 OpenCV 实现）
// 可复现、不依赖 RGA 硬件

#ifndef GOATPOSE_PREPROCESS_H
#define GOATPOSE_PREPROCESS_H

#include <opencv2/opencv.hpp>
#include "types.h"

struct LetterBoxInfo {
    bool  hor;    // true=水平填充, false=垂直填充
    int   pad;    // 填充像素数
    float scale;  // 缩放比例（用于坐标还原）
};

/**
 * @brief 纯 OpenCV letterbox：等比缩放 + 居中填充黑边
 * @param img          输入图像 (BGR, 3 channel)
 * @param img_letterbox 输出图像 (model_w × model_h)
 * @param model_w      模型输入宽度
 * @param model_h      模型输入高度
 * @return LetterBoxInfo 缩放/填充信息（用于坐标还原）
 */
LetterBoxInfo letterbox(const cv::Mat &img, cv::Mat &img_letterbox, int model_w, int model_h);

/**
 * @brief 将 letterbox 后的图像拷贝到 NPU 输入张量
 * @param img    letterbox 后的图像 (尺寸必须 == model_w × model_h)
 * @param tensor 输出张量（data 必须已分配内存）
 */
void cvimg2tensor(const cv::Mat &img, tensor_data_s &tensor);

#endif // GOATPOSE_PREPROCESS_H
