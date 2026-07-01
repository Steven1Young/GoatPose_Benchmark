// GoatPose Benchmark — 性能基准测试
// 用法: ./benchmark <model.rknn> <image.jpg> <keypoint_num>
// 输出: Pre / NPU / Post 三段时延 + FPS

#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#include <string>
#include <opencv2/opencv.hpp>

#include "rknn_engine.h"
#include "preprocess.h"
#include "postprocess.h"
#include "types.h"

static const int WARMUP = 10;
static const int LOOPS  = 1000;

int main(int argc, char **argv) {
    if (argc != 4) {
        printf("用法: ./benchmark <model.rknn> <image.jpg> <keypoint_num>\n");
        printf("示例: ./benchmark Goat-yolov8s-pose.int.rknn test.jpg 19\n");
        return -1;
    }

    std::string model_path = argv[1];
    std::string img_path   = argv[2];
    int kpt_num = std::stoi(argv[3]);

    // ===== 1. 初始化模型 =====
    printf("========== 1. 加载模型 ==========\n");
    RKEngine engine;
    nn_error_e ret = engine.LoadModelFile(model_path.c_str());
    if (ret != NN_SUCCESS) { printf("模型加载失败!\n"); return -1; }

    auto in_shapes  = engine.GetInputShapes();
    auto out_shapes = engine.GetOutputShapes();

    if (in_shapes.size() != 1) { printf("输入张量数!=1\n"); return -1; }
    int model_h = in_shapes[0].dims[1];
    int model_w = in_shapes[0].dims[2];
    printf("模型输入尺寸: %d x %d\n", model_w, model_h);
    printf("输出张量数: %zu (9路输出模型应为9)\n", out_shapes.size());

    // 分配输入张量
    tensor_data_s input_tensor;
    input_tensor.attr.n_dims = 4;
    input_tensor.attr.dims[0] = 1;
    input_tensor.attr.dims[1] = model_h;
    input_tensor.attr.dims[2] = model_w;
    input_tensor.attr.dims[3] = 3;
    input_tensor.attr.size    = 1 * model_h * model_w * 3;
    input_tensor.attr.type    = NN_TENSOR_UINT8;
    input_tensor.attr.layout  = NN_TENSOR_NHWC;
    input_tensor.attr.index   = 0;
    input_tensor.data = malloc(input_tensor.attr.size);

    // 分配输出张量
    bool want_float = false;
    std::vector<int32_t> out_zps;
    std::vector<float>   out_scales;
    std::vector<tensor_data_s> output_tensors;

    // 判断输出类型
    if (out_shapes[0].type == NN_TENSOR_FLOAT16) {
        want_float = true;
        printf("检测到 FP16 输出，使用浮点后处理\n");
    }

    for (size_t i = 0; i < out_shapes.size(); i++) {
        tensor_data_s t;
        t.attr.n_dims  = out_shapes[i].n_dims;
        t.attr.n_elems = out_shapes[i].n_elems;
        for (uint32_t j = 0; j < out_shapes[i].n_dims; j++)
            t.attr.dims[j] = out_shapes[i].dims[j];
        t.attr.type  = want_float ? NN_TENSOR_FLOAT : NN_TENSOR_INT8;
        t.attr.size  = out_shapes[i].n_elems * nn_tensor_type_to_size(t.attr.type);
        t.attr.index = 0;
        t.data = malloc(t.attr.size);
        output_tensors.push_back(t);
        out_zps.push_back(out_shapes[i].zp);
        out_scales.push_back(out_shapes[i].scale);
    }

    // 初始化后处理
    goatpose::init(0.5f, 0.4f, 1, kpt_num, model_w, model_h);

    // ===== 2. 读取测试图 =====
    cv::Mat img = cv::imread(img_path);
    if (img.empty()) { printf("无法读取图片: %s\n", img_path.c_str()); return -1; }
    printf("图片尺寸: %d x %d\n", img.cols, img.rows);

    // ===== 3. Warmup =====
    printf("\n========== 2. 预热 (%d 次) ==========\n", WARMUP);
    for (int i = 0; i < WARMUP; i++) {
        cv::Mat letterbox_img;
        letterbox(img, letterbox_img, model_w, model_h);
        cvimg2tensor(letterbox_img, input_tensor);

        std::vector<tensor_data_s> inputs = {input_tensor};
        engine.Run(inputs, output_tensors, want_float);

        void *out_ptrs[16];
        for (size_t j = 0; j < output_tensors.size(); j++)
            out_ptrs[j] = output_tensors[j].data;
        std::vector<DetectionResult> results;
        goatpose::process((int8_t **)out_ptrs, out_zps, out_scales, want_float, results);
    }
    printf("预热完成\n");

    // ===== 4. 正式测速 =====
    printf("\n========== 3. 性能测试 (%d 次) ==========\n", LOOPS);

    double pre_total = 0, npu_total = 0, post_total = 0;

    for (int i = 0; i < LOOPS; i++) {
        cv::Mat letterbox_img;

        // --- Pre ---
        auto t0 = std::chrono::high_resolution_clock::now();
        letterbox(img, letterbox_img, model_w, model_h);
        cvimg2tensor(letterbox_img, input_tensor);
        auto t1 = std::chrono::high_resolution_clock::now();

        // --- NPU ---
        std::vector<tensor_data_s> inputs = {input_tensor};
        engine.Run(inputs, output_tensors, want_float);
        auto t2 = std::chrono::high_resolution_clock::now();

        // --- Post ---
        void *out_ptrs[16];
        for (size_t j = 0; j < output_tensors.size(); j++)
            out_ptrs[j] = output_tensors[j].data;
        std::vector<DetectionResult> results;
        goatpose::process((int8_t **)out_ptrs, out_zps, out_scales, want_float, results);
        auto t3 = std::chrono::high_resolution_clock::now();

        pre_total  += std::chrono::duration<double, std::milli>(t1 - t0).count();
        npu_total  += std::chrono::duration<double, std::milli>(t2 - t1).count();
        post_total += std::chrono::duration<double, std::milli>(t3 - t2).count();

        if ((i + 1) % 100 == 0) printf("  已测 %d/%d 次...\n", i + 1, LOOPS);
    }

    // ===== 5. 报告 =====
    double pre_avg  = pre_total  / LOOPS;
    double npu_avg  = npu_total  / LOOPS;
    double post_avg = post_total / LOOPS;
    double total_avg = pre_avg + npu_avg + post_avg;

    printf("\n========== 4. 性能报告 ==========\n");
    printf("模型:      %s\n", model_path.c_str());
    printf("图片尺寸:  %d x %d\n", img.cols, img.rows);
    printf("循环次数:  %d\n", LOOPS);
    printf("----------------------------------\n");
    printf("Pre  (ms): %8.3f  |  FPS: %8.1f\n", pre_avg,  1000.0 / pre_avg);
    printf("NPU  (ms): %8.3f  |  FPS: %8.1f\n", npu_avg,  1000.0 / npu_avg);
    printf("Post (ms): %8.3f  |  FPS: %8.1f\n", post_avg, 1000.0 / post_avg);
    printf("----------------------------------\n");
    printf("Total(ms): %8.3f  |  FPS: %8.1f\n", total_avg, 1000.0 / total_avg);
    printf("==================================\n");

    // 释放
    free(input_tensor.data);
    for (auto &t : output_tensors) free(t.data);

    return 0;
}
