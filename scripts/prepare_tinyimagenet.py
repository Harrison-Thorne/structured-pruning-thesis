"""
整理 Tiny-ImageNet-200 val 目录结构，使其与 torchvision ImageFolder 兼容。

原始结构：
  tiny-imagenet-200/val/images/*.JPEG  （所有验证图片混在一起）
  tiny-imagenet-200/val/val_annotations.txt  （图片→类别映射）

整理后结构：
  tiny-imagenet-200/val/{class_id}/*.JPEG

用法：
  python scripts/prepare_tinyimagenet.py --data_dir ./data/tiny-imagenet-200
"""

import os
import shutil
import argparse


def prepare_val(data_dir):
    val_dir    = os.path.join(data_dir, 'val')
    img_dir    = os.path.join(val_dir, 'images')
    annot_file = os.path.join(val_dir, 'val_annotations.txt')

    if not os.path.exists(img_dir):
        print(f'[跳过] {img_dir} 不存在，可能已经整理过了')
        return

    print(f'读取标注文件：{annot_file}')
    img2class = {}
    with open(annot_file) as f:
        for line in f:
            parts = line.strip().split('\t')
            img2class[parts[0]] = parts[1]

    print(f'共 {len(img2class)} 张验证图片，开始整理...')
    for img_name, cls in img2class.items():
        cls_dir = os.path.join(val_dir, cls)
        os.makedirs(cls_dir, exist_ok=True)
        src = os.path.join(img_dir, img_name)
        dst = os.path.join(cls_dir, img_name)
        if os.path.exists(src):
            shutil.move(src, dst)

    # 移除空的 images 目录
    if os.path.exists(img_dir) and not os.listdir(img_dir):
        os.rmdir(img_dir)
        print(f'已删除空目录：{img_dir}')

    print('val 目录整理完成！')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_dir', default='./data/tiny-imagenet-200')
    args = parser.parse_args()
    prepare_val(args.data_dir)
