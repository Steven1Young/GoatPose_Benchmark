// GoatPose Benchmark — RGA 硬件加速预处理（可选编译）
// 编译方式: cmake -DUSE_RGA=ON ..
// 论文中作为 ablation 对比

#ifdef USE_RGA

#include "preprocess.h"
#include <cstdio>
#include <cstring>
#include <cmath>
#include "im2d.h"
#include "rga.h"

LetterBoxInfo letterbox(const cv::Mat &img, cv::Mat &img_letterbox, int model_w, int model_h) {
    if (img.channels() != 3) {
        fprintf(stderr, "[ERROR RGA] image must have 3 channels\n");
        exit(-1);
    }

    int src_w = img.cols, src_h = img.rows;

    float r_w = (float)model_w / src_w;
    float r_h = (float)model_h / src_h;
    float scale = std::min(r_w, r_h);
    int valid_w = (int)std::round(src_w * scale);
    int valid_h = (int)std::round(src_h * scale);
    int pad_x = (model_w - valid_w) / 2;
    int pad_y = (model_h - valid_h) / 2;

    LetterBoxInfo info;
    info.hor   = (r_w > r_h);
    info.pad   = info.hor ? pad_x : pad_y;
    info.scale = scale;

    // 初始化背景画板 (114 灰色)
    img_letterbox = cv::Mat(model_h, model_w, CV_8UC3, cv::Scalar(114, 114, 114));

    // RGA buffer 封装
    rga_buffer_t src = wrapbuffer_virtualaddr((void *)img.data, src_w, src_h, RK_FORMAT_BGR_888);
    rga_buffer_t dst = wrapbuffer_virtualaddr((void *)img_letterbox.data, model_w, model_h, RK_FORMAT_BGR_888);

    im_rect src_rect = {0, 0, src_w, src_h};
    im_rect dst_rect = {pad_x & (~1), pad_y & (~1), valid_w & (~1), valid_h & (~1)};

    rga_buffer_t pat = {0};
    im_rect prect = {0};
    IM_STATUS status = improcess(src, dst, pat, src_rect, dst_rect, prect, 0);

    if (status != IM_STATUS_SUCCESS) {
        fprintf(stderr, "[ERROR RGA] improcess failed: %s\n", imStrError(status));
        exit(-1);
    }

    return info;
}

void cvimg2tensor(const cv::Mat &img, tensor_data_s &tensor) {
    memcpy(tensor.data, img.data, tensor.attr.size);
}

#endif // USE_RGA
