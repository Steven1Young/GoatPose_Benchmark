// GoatPose Benchmark — 预处理实现（纯 OpenCV）

#include "preprocess.h"
#include <cstring>
#include <cstdio>

LetterBoxInfo letterbox(const cv::Mat &img, cv::Mat &img_letterbox, int model_w, int model_h) {
    if (img.channels() != 3) {
        fprintf(stderr, "[ERROR] letterbox: image must have 3 channels\n");
        exit(-1);
    }

    float src_w = (float)img.cols;
    float src_h = (float)img.rows;
    float r_w   = (float)model_w / src_w;
    float r_h   = (float)model_h / src_h;
    float scale = std::min(r_w, r_h);

    int valid_w = (int)std::round(src_w * scale);
    int valid_h = (int)std::round(src_h * scale);
    int pad_x   = (model_w - valid_w) / 2;
    int pad_y   = (model_h - valid_h) / 2;

    LetterBoxInfo info;
    info.hor   = (r_w > r_h);
    info.pad   = info.hor ? pad_x : pad_y;
    info.scale = scale;

    // 先 resize 到有效区域
    cv::Mat resized;
    cv::resize(img, resized, cv::Size(valid_w, valid_h), 0, 0, cv::INTER_LINEAR);

    // 再用灰色 (114,114,114) 填充到 model_w × model_h
    img_letterbox = cv::Mat(model_h, model_w, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(img_letterbox(cv::Rect(pad_x, pad_y, valid_w, valid_h)));

    return info;
}

void cvimg2tensor(const cv::Mat &img, tensor_data_s &tensor) {
    if (img.channels() != 3) {
        fprintf(stderr, "[ERROR] cvimg2tensor: image must have 3 channels\n");
        exit(-1);
    }
    // 直接拷贝（调用方保证 img 尺寸 == 模型输入尺寸）
    memcpy(tensor.data, img.data, tensor.attr.size);
}
