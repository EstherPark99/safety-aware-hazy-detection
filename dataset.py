
import os
import cv2
import torch
import numpy as np
from torch.utils.data import Dataset

class PairedDataset(Dataset):
    def __init__(self, hazy_dir, clean_dir, label_dir, img_size=640):
        self.hazy_dir = hazy_dir
        self.clean_dir = clean_dir
        self.label_dir = label_dir
        self.img_size = img_size
        
        # 파일 리스트 (안개 폴더 기준)
        self.img_files = sorted([f for f in os.listdir(hazy_dir) if f.endswith(('.jpg', '.png', '.jpeg'))])

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        file_name = self.img_files[idx]
        
        hazy_path = os.path.join(self.hazy_dir, file_name)
        clean_path = os.path.join(self.clean_dir, file_name)
        
        label_name = os.path.splitext(file_name)[0] + ".txt"
        label_path = os.path.join(self.label_dir, label_name)

        hazy_img = cv2.imread(hazy_path)
        clean_img = cv2.imread(clean_path)

        if hazy_img is None: raise FileNotFoundError(f"Image not found: {hazy_path}")
        if clean_img is None: raise FileNotFoundError(f"Image not found: {clean_path}")

        hazy_img = cv2.resize(hazy_img, (self.img_size, self.img_size))
        hazy_img = cv2.cvtColor(hazy_img, cv2.COLOR_BGR2RGB)
        
        clean_img = cv2.resize(clean_img, (self.img_size, self.img_size))
        clean_img = cv2.cvtColor(clean_img, cv2.COLOR_BGR2RGB)

        hazy_tensor = torch.from_numpy(hazy_img).permute(2, 0, 1).float() / 255.0
        clean_tensor = torch.from_numpy(clean_img).permute(2, 0, 1).float() / 255.0

        labels = []
        if os.path.exists(label_path):
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id = int(float(parts[0])) 
                        if cls_id == 1: continue # Person 삭제
                        elif cls_id == 2: cls_id = 1 # Head -> 1
                        
                        l = [float(cls_id)] + [float(x) for x in parts[1:]]
                        labels.append(l)
        
        labels_tensor = torch.tensor(labels, dtype=torch.float32) if labels else torch.zeros((0, 5))

        return {
            'img': hazy_tensor,
            'clean_img': clean_tensor,
            'labels': labels_tensor,
            'ori_shape': (self.img_size, self.img_size),
            'resized_shape': (self.img_size, self.img_size),
            'batch_idx': 0 
        }

def yolo_collate_fn(batch):
    imgs = torch.stack([item['img'] for item in batch])
    clean_imgs = torch.stack([item['clean_img'] for item in batch])
    
    batch_bboxes = []
    for i, item in enumerate(batch):
        lbl = item['labels']
        if len(lbl) > 0:
            idx = torch.full((len(lbl), 1), i)
            lbl = torch.cat((idx, lbl), 1)
            batch_bboxes.append(lbl)
            
    batch_bboxes = torch.cat(batch_bboxes, 0) if batch_bboxes else torch.zeros((0, 6))

    return {
        'img': imgs,
        'clean_img': clean_imgs,
        'bboxes': batch_bboxes,
        'batch_idx': batch_bboxes[:, 0] if len(batch_bboxes) > 0 else torch.tensor([]),
        'cls': batch_bboxes[:, 1].view(-1, 1) if len(batch_bboxes) > 0 else torch.tensor([])
    }
