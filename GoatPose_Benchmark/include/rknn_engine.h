// GoatPose Benchmark — RKNN 引擎最小封装
// 只做三件事：Load / GetShapes / Run → Destroy(析构)

#ifndef GOATPOSE_RKNN_ENGINE_H
#define GOATPOSE_RKNN_ENGINE_H

#include <vector>
#include <string>
#include "types.h"
#include "rknn_api.h"

class RKEngine {
public:
    RKEngine();
    ~RKEngine();

    // 禁用拷贝
    RKEngine(const RKEngine &) = delete;
    RKEngine &operator=(const RKEngine &) = delete;

    nn_error_e LoadModelFile(const char *model_path);
    const std::vector<tensor_attr_s> &GetInputShapes()  const { return in_shapes_; }
    const std::vector<tensor_attr_s> &GetOutputShapes() const { return out_shapes_; }
    nn_error_e Run(std::vector<tensor_data_s> &inputs, std::vector<tensor_data_s> &outputs, bool want_float);

private:
    rknn_context rknn_ctx_;
    bool         ctx_created_;
    uint32_t     input_num_;
    uint32_t     output_num_;
    std::vector<tensor_attr_s> in_shapes_;
    std::vector<tensor_attr_s> out_shapes_;
};

#endif // GOATPOSE_RKNN_ENGINE_H
