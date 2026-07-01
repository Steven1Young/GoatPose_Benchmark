#!/usr/bin/env python3
"""
GoatPose Benchmark — OKS mAP 计算脚本
用法: python compute_oks.py <predictions.json> <ground_truth.json>
依赖: pip install pycocotools
"""

import json
import argparse
import numpy as np
from pycocotools.cocoeval import COCOeval
from pycocotools.coco import COCO


def build_gt_coco(test_labels_dir, test_images_dir, output_gt_path, kpt_num=19):
    """
    将 YOLOv8-pose 格式的标注文件转换为 COCO JSON ground truth。
    标注格式: class cx cy w h kpt1x kpt1y v1 ... kptNx kptNy vN
    """
    import os

    images = []
    annotations = []
    ann_id = 0

    label_files = sorted([f for f in os.listdir(test_labels_dir) if f.endswith('.txt')])

    for img_id, lf in enumerate(label_files):
        # 找到对应的图片
        base_name = os.path.splitext(lf)[0]
        img_file = None
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            candidate = os.path.join(test_images_dir, base_name + ext)
            if os.path.exists(candidate):
                img_file = candidate
                break
        if img_file is None:
            print(f"  [WARN] 找不到对应图片: {base_name}")
            continue

        # 读取图片尺寸
        import cv2
        img = cv2.imread(img_file)
        if img is None:
            continue
        h, w = img.shape[:2]

        images.append({
            "id": img_id,
            "file_name": os.path.basename(img_file),
            "width": w,
            "height": h
        })

        # 读取标注
        with open(os.path.join(test_labels_dir, lf), 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5 + kpt_num * 3:
                    continue
                parts = [float(x) for x in parts]
                cls_id = int(parts[0])
                cx, cy, bw, bh = parts[1:5]

                # YOLO 归一化坐标 → 绝对像素坐标
                x = (cx - bw / 2) * w
                y = (cy - bh / 2) * h
                abs_w = bw * w
                abs_h = bh * h

                keypoints = []
                for k in range(kpt_num):
                    kx = parts[5 + k * 3 + 0] * w
                    ky = parts[5 + k * 3 + 1] * h
                    kv = int(parts[5 + k * 3 + 2])
                    keypoints.extend([kx, ky, kv])

                annotations.append({
                    "id": ann_id,
                    "image_id": img_id,
                    "category_id": cls_id + 1,
                    "bbox": [x, y, abs_w, abs_h],
                    "area": abs_w * abs_h,
                    "iscrowd": 0,
                    "keypoints": keypoints,
                    "num_keypoints": kpt_num
                })
                ann_id += 1

    gt_coco = {
        "images": images,
        "annotations": annotations,
        "categories": [{
            "id": 1,
            "name": "goat",
            "supercategory": "animal",
            "keypoints": [f"kpt_{i}" for i in range(kpt_num)],
            "skeleton": []  # 不定义 skeleton，OKS 计算不依赖
        }]
    }

    with open(output_gt_path, 'w') as f:
        json.dump(gt_coco, f, indent=2)

    print(f"GT JSON 已保存: {output_gt_path}")
    print(f"  图片: {len(images)}, 标注: {len(annotations)}")
    return output_gt_path


def main():
    parser = argparse.ArgumentParser(description="GoatPose OKS mAP 计算")
    parser.add_argument('--pred', required=True, help='predictions.json (evaluation.cpp 输出)')
    parser.add_argument('--gt', help='ground_truth.json (已有COCO GT文件)')
    parser.add_argument('--labels_dir', help='YOLO格式标注目录 (自动转换)')
    parser.add_argument('--images_dir', help='测试图片目录 (配合 --labels_dir)')
    parser.add_argument('--kpt_num', type=int, default=19, help='关键点数量')
    args = parser.parse_args()

    gt_path = args.gt

    # 如果没有现成 GT JSON，自动从 YOLO 标注转换
    if gt_path is None:
        if args.labels_dir is None or args.images_dir is None:
            print("[ERROR] 请提供 --gt <gt.json> 或 --labels_dir + --images_dir")
            return
        gt_path = "ground_truth.json"
        build_gt_coco(args.labels_dir, args.images_dir, gt_path, args.kpt_num)

    # 加载并评估
    coco_gt = COCO(gt_path)
    coco_dt = coco_gt.loadRes(args.pred)

    coco_eval = COCOeval(coco_gt, coco_dt, 'keypoints')

    # 设置自定义 sigmas（19 关键点；默认 COCO sigmas 只有 17 个）
    coco_eval.params.kpt_oks_sigmas = np.array([0.05] * args.kpt_num)

    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    # 提取关键指标
    stats = coco_eval.stats
    print("\n========== OKS mAP 关键指标 ==========")
    print(f"AP @ OKS=0.50:0.95 (mAP):       {stats[0]:.4f}")
    print(f"AP @ OKS=0.50:                   {stats[1]:.4f}")
    print(f"AP @ OKS=0.75:                   {stats[2]:.4f}")
    print(f"AP @ medium:                     {stats[3]:.4f}")
    print(f"AP @ large:                      {stats[4]:.4f}")
    print(f"AR @ OKS=0.50:0.95:              {stats[5]:.4f}")
    print("========================================")


if __name__ == '__main__':
    main()
