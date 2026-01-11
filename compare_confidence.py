import torch
import numpy as np
import os
import torchvision
from tqdm import tqdm
from torch.utils.data import DataLoader

# 사용자 정의 모듈 (경로 확인 필수)
from dataset import PairedDataset, yolo_collate_fn
from yolo_multitask import YOLOv8_MultiTask

# --- [1. 설정] ---
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BASE_DIR = "/content/drive/MyDrive/yolo_project"
IMG_SIZE = 640
CONF_THRES = 0.25 
IOU_THRES = 0.45

VAL_PATHS = {
    'hazy':  "/content/drive/MyDrive/yolo_data/haze/val",
    'clean': "/content/drive/MyDrive/yolo_data/clean/images/val",
    'label': "/content/drive/MyDrive/yolo_data/clean/labels/val"
}

# 비교할 모델 리스트 (파일명과 nc 값을 정확히 입력하세요)
MODEL_FILES = [
    #{"name": "cosine_scheduling_50.pt", "nc": 2},
    #{"name": "best_exp_decay_model_cos_lr.pt", "nc": 2},
    #{"name": "exp_decay_fixed_lr.pt", "nc": 2},
    #{"name": "aware_50.pt", "nc": 4}
    #{"name": "best_multitask_model_50.pt", "nc": 2},
    {"name": "last_train_v5.pt", "nc": 2}
]

# --- [2. 필수 유틸리티 함수] ---

def custom_nms(prediction, conf_thres=0.25, iou_thres=0.45):
    """예측값에서 중복 박스를 제거하는 NMS 함수"""
    if isinstance(prediction, (tuple, list)):
        prediction = prediction[0]
    prediction = prediction.transpose(-1, -2)

    output = []
    for xi, x in enumerate(prediction):
        boxes = x[:, :4]
        scores = x[:, 4:]
        max_scores, class_ids = scores.max(dim=1)
        mask = max_scores > conf_thres
        
        boxes = boxes[mask]
        max_scores = max_scores[mask]
        class_ids = class_ids[mask]
        
        if boxes.shape[0] == 0: 
            output.append(torch.zeros((0, 6), device=prediction.device))
            continue

        # Box 변환: [cx, cy, w, h] -> [x1, y1, x2, y2]
        xyxy = torch.zeros_like(boxes)
        xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
        xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
        xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
        xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2

        max_wh = 7680
        c = class_ids * max_wh
        boxes_for_nms = xyxy + c[:, None]
        
        keep = torchvision.ops.nms(boxes_for_nms, max_scores, iou_thres)
        det = torch.cat([xyxy[keep], max_scores[keep, None], class_ids[keep, None].float()], dim=1)
        output.append(det)
    return output

def calculate_batch_iou(box1, box2):
    """두 박스 집합 간의 IoU를 계산"""
    if box1.shape[0] == 0 or box2.shape[0] == 0:
        return torch.zeros((box1.shape[0], box2.shape[0]), device=box1.device)
    lt = torch.max(box1[:, None, :2], box2[:, :2])
    rb = torch.min(box1[:, None, 2:], box2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    return inter / (area1[:, None] + area2 - inter + 1e-7)

# --- [3. 분석 핵심 로직] ---

def get_model_confidence(weight_path, nc_model, val_loader):
    model = YOLOv8_MultiTask(cfg='yolov8n.yaml', nc=nc_model)
    
    checkpoint = torch.load(weight_path, map_location=DEVICE)
    state_dict = checkpoint['model_state_dict'] if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict)
    model.to(DEVICE).eval()

    tp_confidences = []
    all_confidences = []

    for batch in tqdm(val_loader, desc=f"Evaluating {os.path.basename(weight_path)}", leave=False):
        imgs = batch['img'].to(DEVICE)
        gt_labels = batch.get('bboxes', None)

        with torch.no_grad():
            preds_det_raw, _ = model(imgs)
        
        preds = custom_nms(preds_det_raw, conf_thres=CONF_THRES, iou_thres=IOU_THRES)
        
        for si, pred in enumerate(preds):
            if len(pred) == 0: continue
            all_confidences.extend(pred[:, 4].cpu().tolist())
            
            gt = gt_labels[gt_labels[:, 0] == si].to(DEVICE)
            nl = len(gt)
            
            if nl > 0:
                gt_pixel = gt[:, 2:].clone()
                gt_pixel[:, 0] = (gt[:, 2] - gt[:, 4] / 2) * IMG_SIZE
                gt_pixel[:, 1] = (gt[:, 3] - gt[:, 5] / 2) * IMG_SIZE
                gt_pixel[:, 2] = (gt[:, 2] + gt[:, 4] / 2) * IMG_SIZE
                gt_pixel[:, 3] = (gt[:, 3] + gt[:, 5] / 2) * IMG_SIZE

                ious = calculate_batch_iou(pred[:, :4], gt_pixel)
                for i in range(len(pred)):
                    best_iou, best_idx = ious[i].max(0)
                    # 클래스 일치 여부 확인 (nc가 다를 경우 주의)
                    if best_iou > 0.5 and pred[i, 5] == gt[best_idx, 1]:
                        tp_confidences.append(pred[i, 4].item())

    return {
        "avg_all_conf": np.mean(all_confidences) if all_confidences else 0,
        "avg_tp_conf": np.mean(tp_confidences) if tp_confidences else 0,
        "det_count": len(all_confidences)
    }

def compare_models():
    val_ds = PairedDataset(VAL_PATHS['hazy'], VAL_PATHS['clean'], VAL_PATHS['label'])
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=yolo_collate_fn)

    print("\n🚀 모델별 Confidence Score 비교 분석 시작")
    print("=" * 85)
    print(f"{'Model File':<35} | {'Avg TP Conf':<12} | {'Avg All Conf':<12} | {'Det Count'}")
    print("-" * 85)

    for m_info in MODEL_FILES:
        file_name = m_info["name"]
        nc = m_info["nc"]
        path = os.path.join(BASE_DIR, "weights", file_name)

        if not os.path.exists(path):
            print(f"⚠️ 파일 없음: {file_name}")
            continue

        res = get_model_confidence(path, nc, val_loader)
        print(f"{file_name:<35} | {res['avg_tp_conf']:<12.4f} | {res['avg_all_conf']:<12.4f} | {res['det_count']}")

    print("=" * 85)

if __name__ == "__main__":
    compare_models()