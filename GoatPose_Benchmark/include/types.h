// GoatPose Benchmark — 数据类型定义
// 无 OpenCV 依赖，纯 C 结构

#ifndef GOATPOSE_TYPES_H
#define GOATPOSE_TYPES_H

#include <stdint.h>
#include <stdlib.h>
#include <vector>
#include <string>

// ======================== 错误码 ========================
typedef enum {
    NN_SUCCESS = 0,
    NN_LOAD_MODEL_FAIL = -1,
    NN_RKNN_INIT_FAIL = -2,
    NN_RKNN_QUERY_FAIL = -3,
    NN_RKNN_INPUT_SET_FAIL = -4,
    NN_RKNN_RUNTIME_ERROR = -5,
    NN_IO_NUM_NOT_MATCH = -6,
    NN_RKNN_OUTPUT_GET_FAIL = -7,
    NN_RKNN_INPUT_ATTR_ERROR = -8,
    NN_RKNN_OUTPUT_ATTR_ERROR = -9,
    NN_RKNN_MODEL_NOT_LOAD = -10,
} nn_error_e;

// ======================== 张量类型 ========================
typedef enum {
    NN_TENSORT_LAYOUT_UNKNOWN = 0,
    NN_TENSOR_NCHW = 1,
    NN_TENSOR_NHWC = 2,
} tensor_layout_e;

typedef enum {
    NN_TENSOR_INT8 = 1,
    NN_TENSOR_UINT8 = 2,
    NN_TENSOR_FLOAT = 3,
    NN_TENSOR_FLOAT16 = 4,
} tensor_datatype_e;

static const int kMaxNumDims = 4;

typedef struct {
    uint32_t index;
    uint32_t n_dims;
    uint32_t dims[kMaxNumDims];
    uint32_t n_elems;
    uint32_t size;
    tensor_datatype_e type;
    tensor_layout_e layout;
    int32_t zp;
    float scale;
} tensor_attr_s;

typedef struct {
    tensor_attr_s attr;
    void *data;
} tensor_data_s;

inline size_t nn_tensor_type_to_size(tensor_datatype_e type) {
    switch (type) {
        case NN_TENSOR_INT8:   return sizeof(int8_t);
        case NN_TENSOR_UINT8:  return sizeof(uint8_t);
        case NN_TENSOR_FLOAT:  return sizeof(float);
        case NN_TENSOR_FLOAT16:return sizeof(uint16_t);
        default:               return 0;
    }
}

// ======================== 检测结果类型 ========================
struct KeyPoint {
    float x;
    float y;
    float score;
    int   id;
};

struct DetectRect {
    float xmin;
    float ymin;
    float xmax;
    float ymax;
    float score;
    int   classId;
    std::vector<KeyPoint> keyPoints;  // 19 个关键点
};

struct DetectionResult {
    int   class_id;
    float confidence;
    float xmin, ymin, xmax, ymax; // 归一化坐标 [0,1]
    std::vector<KeyPoint> keypoints; // 19 个关键点
};

// COCO JSON 导出用的轻量结构
struct CocoPrediction {
    int   image_id;
    int   category_id;
    float bbox[4];          // [x, y, w, h] 绝对像素坐标
    float score;
    float keypoints[19*3];  // [x1,y1,v1, x2,y2,v2, ...]
};

#endif // GOATPOSE_TYPES_H
