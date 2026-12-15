import os
import json
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

class KneeDataset(Dataset):
    def __init__(self, img_dir, json_dir, file_list, mode='train', input_size=(1024, 1024)):
        self.img_dir = img_dir
        self.json_dir = json_dir
        self.file_list = file_list
        self.input_size = input_size
        
        # 1. 基础增强
        base_aug = [
            A.LongestMaxSize(max_size=input_size[0]), 
            A.PadIfNeeded(
                min_height=input_size[0], min_width=input_size[1],
                border_mode=cv2.BORDER_CONSTANT, value=0, mask_value=0
            ),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ]
        
        # 2. 训练增强逻辑
        if mode == 'train':
            self.transform = A.Compose([
                A.CLAHE(clip_limit=6.0, tile_grid_size=(8, 8), p=1.0),
                A.RandomBrightnessContrast(brightness_limit=0.25, contrast_limit=0.25, p=0.5),
                A.ShiftScaleRotate(
                    shift_limit=0.2, 
                    scale_limit=0.25, 
                    rotate_limit=20, 
                    border_mode=cv2.BORDER_CONSTANT, value=0, p=0.8
                ),
                *base_aug
            ], keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))
        else:
            self.transform = A.Compose([
                A.CLAHE(clip_limit=6.0, tile_grid_size=(8, 8), p=1.0), 
                *base_aug
            ], keypoint_params=A.KeypointParams(format='xy', remove_invisible=False))

    def parse_json(self, json_path):
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        kpts = np.zeros((10, 2), dtype=np.float32)
        weights = np.zeros((10, 1), dtype=np.float32)
        
        for shape in data.get('shapes', []):
            label_str = str(shape['label']).strip().lower()
            pts = shape['points']
            shape_type = shape.get('shape_type', 'point').lower()
            
            idx = -1 
            if label_str.isdigit():
                val = int(label_str)
                if 1 <= val <= 10:
                    idx = val - 1 
            else:
                if 'hip' in label_str or 'pt1' == label_str: idx = 0
                elif 'pt2' in label_str: idx = 1
                elif 'knee_top' in label_str or 'top_mid' in label_str or 'pt3' in label_str: idx = 2
                elif 'pt4' in label_str: idx = 3
                elif 'pt5' in label_str: idx = 4
                elif 'pt6' in label_str: idx = 5
                elif 'pt7' in label_str: idx = 6
                elif 'knee_bot' in label_str or 'bot_mid' in label_str or 'pt8' in label_str: idx = 7
                elif 'pt9' in label_str or 'ankle' in label_str: idx = 8
                elif 'pt10' in label_str: idx = 9

            if idx != -1 and len(pts) > 0:
                is_circle = (label_str == '1') or (shape_type == 'circle')
                is_line = (label_str in ['3', '8']) or (shape_type == 'line')
                
                if is_circle:
                    kpts[idx] = pts[0]
                elif is_line and len(pts) >= 2:
                    kpts[idx] = [(pts[0][0]+pts[1][0])/2, (pts[0][1]+pts[1][1])/2]
                else:
                    kpts[idx] = pts[0]
                weights[idx] = 1.0

        return kpts, weights

    def __getitem__(self, idx):
        fname = self.file_list[idx]
        img_path = os.path.join(self.img_dir, fname + '.jpg')
        if not os.path.exists(img_path): 
            img_path = os.path.join(self.img_dir, fname + '.png')
        
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        json_path = os.path.join(self.json_dir, fname + '.json')
        kpts, weights = self.parse_json(json_path)
        
        aug = self.transform(image=img, keypoints=kpts)
        img_t, kpts_t = aug['image'], aug['keypoints']
        
        _, new_h, new_w = img_t.shape
        
        # 转换为 Tensor
        kpts_t = torch.as_tensor(kpts_t, dtype=torch.float32)
        weights_t = torch.as_tensor(weights, dtype=torch.float32)
        
        # 归一化 [-1, 1]
        scale = torch.tensor([new_w, new_h], dtype=torch.float32)
        kpts_norm = (kpts_t / scale) * 2 - 1
        
        return img_t, kpts_norm, weights_t

    def __len__(self):
        return len(self.file_list)