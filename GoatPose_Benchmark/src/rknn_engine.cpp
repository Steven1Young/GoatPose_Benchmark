// GoatPose Benchmark — RKNN 引擎实现

#include "rknn_engine.h"
#include <cstdio>
#include <cstring>
#include <cstdlib>

// ======================== 内部辅助函数 ========================

static const int kMaxIONum = 10;

static unsigned char *load_model_file(const char *filename, int *model_size) {
    FILE *fp = fopen(filename, "rb");
    if (!fp) {
        fprintf(stderr, "[ERROR] fopen %s fail!\n", filename);
        return nullptr;
    }
    fseek(fp, 0, SEEK_END);
    int len = ftell(fp);
    auto *model = (unsigned char *)malloc(len);
    fseek(fp, 0, SEEK_SET);
    if (len != (int)fread(model, 1, len, fp)) {
        fprintf(stderr, "[ERROR] fread %s fail!\n", filename);
        free(model);
        fclose(fp);
        return nullptr;
    }
    fclose(fp);
    *model_size = len;
    return model;
}

static const char *tensor_type_name(rknn_tensor_type t) {
    switch (t) {
        case RKNN_TENSOR_FLOAT32: return "FP32";
        case RKNN_TENSOR_FLOAT16: return "FP16";
        case RKNN_TENSOR_INT8:    return "INT8";
        case RKNN_TENSOR_UINT8:   return "UINT8";
        default:                  return "UNKNOWN";
    }
}

static tensor_layout_e rknn_layout_to_nn(rknn_tensor_format fmt) {
    if (fmt == RKNN_TENSOR_NCHW) return NN_TENSOR_NCHW;
    if (fmt == RKNN_TENSOR_NHWC) return NN_TENSOR_NHWC;
    return NN_TENSORT_LAYOUT_UNKNOWN;
}

static tensor_datatype_e rknn_type_to_nn(rknn_tensor_type t) {
    switch (t) {
        case RKNN_TENSOR_UINT8:   return NN_TENSOR_UINT8;
        case RKNN_TENSOR_FLOAT32: return NN_TENSOR_FLOAT;
        case RKNN_TENSOR_INT8:    return NN_TENSOR_INT8;
        case RKNN_TENSOR_FLOAT16: return NN_TENSOR_FLOAT16;
        default:                  return NN_TENSOR_UINT8;
    }
}

static tensor_attr_s convert_attr(const rknn_tensor_attr &src) {
    tensor_attr_s dst;
    dst.n_dims = src.n_dims;
    dst.index  = src.index;
    for (int i = 0; i < src.n_dims; ++i) dst.dims[i] = src.dims[i];
    dst.size    = src.size;
    dst.n_elems = src.n_elems;
    dst.layout  = rknn_layout_to_nn(src.fmt);
    dst.type    = rknn_type_to_nn(src.type);
    dst.zp      = src.zp;
    dst.scale   = src.scale;
    return dst;
}

static rknn_tensor_type nn_type_to_rknn(tensor_datatype_e t) {
    switch (t) {
        case NN_TENSOR_UINT8: return RKNN_TENSOR_UINT8;
        case NN_TENSOR_FLOAT: return RKNN_TENSOR_FLOAT32;
        default:              return RKNN_TENSOR_UINT8;
    }
}

static rknn_tensor_format nn_layout_to_rknn(tensor_layout_e l) {
    return (l == NN_TENSOR_NCHW) ? RKNN_TENSOR_NCHW : RKNN_TENSOR_NHWC;
}

// ======================== RKEngine 实现 ========================

RKEngine::RKEngine() : rknn_ctx_(0), ctx_created_(false), input_num_(0), output_num_(0) {}

RKEngine::~RKEngine() {
    if (ctx_created_) {
        rknn_destroy(rknn_ctx_);
        printf("[INFO] rknn context destroyed\n");
    }
}

nn_error_e RKEngine::LoadModelFile(const char *model_path) {
    int model_len = 0;
    auto *model = load_model_file(model_path, &model_len);
    if (!model) return NN_LOAD_MODEL_FAIL;

    int ret = rknn_init(&rknn_ctx_, model, model_len, 0, nullptr);
    free(model);
    if (ret < 0) {
        fprintf(stderr, "[ERROR] rknn_init fail! ret=%d\n", ret);
        return NN_RKNN_INIT_FAIL;
    }
    ctx_created_ = true;
    printf("[INFO] rknn_init success\n");

    // 获取 SDK 版本
    rknn_sdk_version ver;
    ret = rknn_query(rknn_ctx_, RKNN_QUERY_SDK_VERSION, &ver, sizeof(ver));
    if (ret >= 0) {
        printf("[INFO] RKNN API: %s, Driver: %s\n", ver.api_version, ver.drv_version);
    }

    // 获取输入输出数量
    rknn_input_output_num io_num;
    ret = rknn_query(rknn_ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
    if (ret != RKNN_SUCC) return NN_RKNN_QUERY_FAIL;
    input_num_  = io_num.n_input;
    output_num_ = io_num.n_output;
    printf("[INFO] model input num: %d, output num: %d\n", input_num_, output_num_);

    // 获取输入属性
    printf("[INFO] --- input tensors ---\n");
    for (uint32_t i = 0; i < input_num_; i++) {
        rknn_tensor_attr attr;
        memset(&attr, 0, sizeof(attr));
        attr.index = i;
        ret = rknn_query(rknn_ctx_, RKNN_QUERY_INPUT_ATTR, &attr, sizeof(attr));
        if (ret != RKNN_SUCC) return NN_RKNN_QUERY_FAIL;
        in_shapes_.push_back(convert_attr(attr));
        printf("  [%d] dims=[%d,%d,%d,%d] size=%d type=%s\n",
               i, attr.dims[0], attr.dims[1], attr.dims[2], attr.dims[3],
               attr.size, tensor_type_name(attr.type));
    }

    // 获取输出属性
    printf("[INFO] --- output tensors ---\n");
    for (uint32_t i = 0; i < output_num_; i++) {
        rknn_tensor_attr attr;
        memset(&attr, 0, sizeof(attr));
        attr.index = i;
        ret = rknn_query(rknn_ctx_, RKNN_QUERY_OUTPUT_ATTR, &attr, sizeof(attr));
        if (ret != RKNN_SUCC) return NN_RKNN_QUERY_FAIL;
        out_shapes_.push_back(convert_attr(attr));
        printf("  [%d] dims=[%d,%d,%d,%d] size=%d type=%s zp=%d scale=%.6f\n",
               i, attr.dims[0], attr.dims[1], attr.dims[2], attr.dims[3],
               attr.size, tensor_type_name(attr.type), attr.zp, attr.scale);
    }

    return NN_SUCCESS;
}

nn_error_e RKEngine::Run(std::vector<tensor_data_s> &inputs, std::vector<tensor_data_s> &outputs, bool want_float) {
    if (inputs.size() != input_num_ || outputs.size() != output_num_) {
        fprintf(stderr, "[ERROR] IO num mismatch: inputs=%zu/%u outputs=%zu/%u\n",
                inputs.size(), input_num_, outputs.size(), output_num_);
        return NN_IO_NUM_NOT_MATCH;
    }

    // 设置输入
    rknn_input rk_inputs[kMaxIONum];
    memset(rk_inputs, 0, sizeof(rk_inputs));
    for (size_t i = 0; i < inputs.size(); i++) {
        rk_inputs[i].index = inputs[i].attr.index;
        rk_inputs[i].type  = nn_type_to_rknn(inputs[i].attr.type);
        rk_inputs[i].size  = inputs[i].attr.size;
        rk_inputs[i].fmt   = nn_layout_to_rknn(inputs[i].attr.layout);
        rk_inputs[i].buf   = inputs[i].data;
    }
    int ret = rknn_inputs_set(rknn_ctx_, (uint32_t)inputs.size(), rk_inputs);
    if (ret < 0) {
        fprintf(stderr, "[ERROR] rknn_inputs_set fail! ret=%d\n", ret);
        return NN_RKNN_INPUT_SET_FAIL;
    }

    // 推理
    ret = rknn_run(rknn_ctx_, nullptr);
    if (ret < 0) {
        fprintf(stderr, "[ERROR] rknn_run fail! ret=%d\n", ret);
        return NN_RKNN_RUNTIME_ERROR;
    }

    // 获取输出
    rknn_output rk_outputs[kMaxIONum];
    memset(rk_outputs, 0, sizeof(rk_outputs));
    for (uint32_t i = 0; i < output_num_; i++) {
        rk_outputs[i].want_float = want_float ? 1 : 0;
    }
    ret = rknn_outputs_get(rknn_ctx_, output_num_, rk_outputs, nullptr);
    if (ret < 0) {
        fprintf(stderr, "[ERROR] rknn_outputs_get fail! ret=%d\n", ret);
        return NN_RKNN_OUTPUT_GET_FAIL;
    }

    // 拷贝数据
    for (uint32_t i = 0; i < output_num_; i++) {
        memcpy(outputs[i].data, rk_outputs[i].buf, outputs[i].attr.size);
        free(rk_outputs[i].buf);
    }

    return NN_SUCCESS;
}
