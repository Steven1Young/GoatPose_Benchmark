// GoatPose Benchmark — 精度评估
// 用法: ./evaluation <model.rknn> <test_images_dir> <output.json> <keypoint_num>
// 输出: COCO 格式 JSON，可用 pycocotools 计算 OKS mAP

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>
#include <string>
#include <opencv2/opencv.hpp>
#include <dirent.h>

#include "rknn_engine.h"
#include "preprocess.h"
#include "postprocess.h"
#include "types.h"

// 简单的 JSON 写入（不引入第三方库）
static void write_coco_json(const std::vector<CocoPrediction> &preds,
                            const std::string &path) {
    std::ofstream f(path);
    f << "[\n";
    for (size_t i = 0; i < preds.size(); i++) {
        const auto &p = preds[i];
        f << "  {\n";
        f << "    \"image_id\": " << p.image_id << ",\n";
        f << "    \"category_id\": " << p.category_id << ",\n";
        f << "    \"bbox\": [" << p.bbox[0] << ", " << p.bbox[1] << ", "
          << p.bbox[2] << ", " << p.bbox[3] << "],\n";
        f << "    \"score\": " << p.score << ",\n";
        f << "    \"keypoints\": [";
        for (int k = 0; k < 19; k++) {
            f << p.keypoints[k * 3 + 0] << ", "
              << p.keypoints[k * 3 + 1] << ", "
              << p.keypoints[k * 3 + 2];
            if (k < 18) f << ", ";
        }
        f << "]\n";
        f << "  }";
        if (i < preds.size() - 1) f << ",";
        f << "\n";
    }
    f << "]\n";
    f.close();
}

// 获取目录下所有图片文件
static std::vector<std::string> list_images(const std::string &dir) {
    std::vector<std::string> files;
    DIR *d = opendir(dir.c_str());
    if (!d) return files;
    struct dirent *ent;
    while ((ent = readdir(d)) != nullptr) {
        std::string name = ent->d_name;
        if (name == "." || name == "..") continue;
        std::string ext = name.substr(name.find_last_of('.') + 1);
        if (ext == "jpg" || ext == "jpeg" || ext == "png" || ext == "bmp")
            files.push_back(name);
    }
    closedir(d);
    std::sort(files.begin(), files.end());
    return files;
}

int main(int argc, char **argv) {
    if (argc != 5) {
        printf("用法: ./evaluation <model.rknn> <test_images_dir> <output.json> <keypoint_num>\n");
        printf("示例: ./evaluation Goat-yolov8s-pose.int.rknn ../dataset/test/images predictions.json 19\n");
        return -1;
    }

    std::string model_path = argv[1];
    std::string img_dir    = argv[2];
    std::string out_json   = argv[3];
    int kpt_num = std::stoi(argv[4]);

    // ===== 1. 加载模型 =====
    printf("========== 1. 加载模型 ==========\n");
    RKEngine engine;
    nn_error_e ret = engine.LoadModelFile(model_path.c_str());
    if (ret != NN_SUCCESS) { printf("模型加载失败!\n"); return -1; }

    auto in_shapes  = engine.GetInputShapes();
    auto out_shapes = engine.GetOutputShapes();

    int model_h = in_shapes[0].dims[1];
    int model_w = in_shapes[0].dims[2];
    printf("模型输入: %dx%d, 输出张量: %zu\n", model_w, model_h, out_shapes.size());

    // 分配输入/输出张量
    tensor_data_s input_tensor;
    input_tensor.attr.n_dims  = 4;
    input_tensor.attr.dims[0] = 1;
    input_tensor.attr.dims[1] = model_h;
    input_tensor.attr.dims[2] = model_w;
    input_tensor.attr.dims[3] = 3;
    input_tensor.attr.size    = 1 * model_h * model_w * 3;
    input_tensor.attr.type    = NN_TENSOR_UINT8;
    input_tensor.attr.layout  = NN_TENSOR_NHWC;
    input_tensor.attr.index   = 0;
    input_tensor.data = malloc(input_tensor.attr.size);

    bool want_float = (out_shapes[0].type == NN_TENSOR_FLOAT16);
    std::vector<int32_t> out_zps;
    std::vector<float>   out_scales;
    std::vector<tensor_data_s> output_tensors;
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

    goatpose::init(0.5f, 0.4f, 1, kpt_num, model_w, model_h);

    // ===== 2. 遍历测试集 =====
    auto files = list_images(img_dir);
    printf("\n========== 2. 推理 (%zu 张图片) ==========\n", files.size());

    std::vector<CocoPrediction> all_preds;

    for (size_t idx = 0; idx < files.size(); idx++) {
        std::string img_path = img_dir + "/" + files[idx];
        cv::Mat img = cv::imread(img_path);
        if (img.empty()) { printf("  跳过: %s\n", files[idx].c_str()); continue; }

        // 前处理
        cv::Mat letterbox_img;
        LetterBoxInfo lb = letterbox(img, letterbox_img, model_w, model_h);
        cvimg2tensor(letterbox_img, input_tensor);

        // NPU 推理
        std::vector<tensor_data_s> inputs = {input_tensor};
        engine.Run(inputs, output_tensors, want_float);

        // 后处理
        void *out_ptrs[16];
        for (size_t j = 0; j < output_tensors.size(); j++)
            out_ptrs[j] = output_tensors[j].data;
        std::vector<DetectionResult> results;
        goatpose::process((int8_t **)out_ptrs, out_zps, out_scales, want_float, results);

        // 坐标还原
        goatpose::restore_coords(results, img.cols, img.rows,
                                 lb.scale, lb.hor, lb.pad);

        // 格式化输出
        for (const auto &r : results) {
            CocoPrediction p;
            p.image_id    = (int)idx;
            p.category_id = 1;
            p.score       = r.confidence;
            float w = r.xmax - r.xmin;
            float h = r.ymax - r.ymin;
            p.bbox[0] = r.xmin; p.bbox[1] = r.ymin;
            p.bbox[2] = w;      p.bbox[3] = h;

            for (int k = 0; k < kpt_num && k < 19; k++) {
                p.keypoints[k * 3 + 0] = r.keypoints[k].x;
                p.keypoints[k * 3 + 1] = r.keypoints[k].y;
                // visibility: score<0.5→0(not visible), <0.7→1(occluded), else→2(visible)
                float s = r.keypoints[k].score;
                p.keypoints[k * 3 + 2] = (s < 0.5f) ? 0.0f : ((s < 0.7f) ? 1.0f : 2.0f);
            }
            all_preds.push_back(p);
        }

        if ((idx + 1) % 20 == 0 || idx + 1 == files.size()) {
            printf("  进度: %zu/%zu, 累计检测: %zu\n",
                   idx + 1, files.size(), all_preds.size());
        }
    }

    // ===== 3. 写出 JSON =====
    write_coco_json(all_preds, out_json);
    printf("\n========== 3. 结果已保存 ==========\n");
    printf("文件: %s\n", out_json.c_str());
    printf("图片数: %zu, 检测数: %zu\n", files.size(), all_preds.size());

    // 释放
    free(input_tensor.data);
    for (auto &t : output_tensors) free(t.data);

    return 0;
}
