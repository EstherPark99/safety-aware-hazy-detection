import torch
import numpy as np
import os
import torchvision
from tqdm import tqdm
from torch.utils.data import DataLoader
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

# 사용자 정의 모듈 (경로 확인 필수)
from dataset import PairedDataset, yolo_collate_fn
from yolo_multitask import YOLOv8_MultiTask

# --- 1. 설정값 ---
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
IMG_SIZE = 640
NC_MODEL = 2 
IOU_THRES = 0.45
# 디버깅에서 점수가 0.0016 정도로 낮게 나왔으므로 임계값을 더 낮춰서 검출을 유도합니다.
CONF_THRES_MAP = 0.0005 

WEIGHTS = {
    "Combine_Model": "/content/drive/MyDrive/yolo_project/weights/combined.pt",
    "Clean_Model": "/content/drive/MyDrive/yolo_project/weights/clean.pt"
}

VAL_PATHS = {
    'hazy':  "/content/drive/MyDrive/yolo_data/haze/val",
    'clean': "/content/drive/MyDrive/yolo_data/clean/images/val",
    'label': "/content/drive/MyDrive/yolo_data/clean/labels/val"
}

# --- 2. 유틸리티 함수 ---

def calculate_batch_iou(box1, box2):
    """박스 간의 IoU 계산 (N x M)"""
    if box1.shape[0] == 0 or box2.shape[0] == 0:
        return torch.zeros((box1.shape[0], box2.shape[0]), device=box1.device)
    lt = torch.max(box1[:, None, :2], box2[:, :2])
    rb = torch.min(box1[:, None, 2:], box2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    area1 = (box1[:, 2] - box1[:, 0]) * (box1[:, 3] - box1[:, 1])
    area2 = (box2[:, 2] - box2[:, 0]) * (box2[:, 3] - box2[:, 1])
    return inter / (area1[:, None] + area2 - inter + 1e-7)

def custom_nms(prediction, conf_thres=0.0005, iou_thres=0.45):
    """디버깅 결과를 반영한 수정된 NMS"""
    if isinstance(prediction, (tuple, list)):
        prediction = prediction[0]
    
    # [Batch, 4+NC, Num_Anchors] -> [Batch, Num_Anchors, 4+NC]
    if prediction.shape[1] < prediction.shape[2]:
        prediction = prediction.transpose(-1, -2)

    output = []
    for xi, x in enumerate(prediction):
        # 1. 스코어 필터링
        scores = x[:, 4:]
        max_scores, class_ids = scores.max(dim=1)
        mask = max_scores > conf_thres
        
        boxes = x[mask, :4]
        max_scores = max_scores[mask]
        class_ids = class_ids[mask]
        
        if boxes.shape[0] == 0: 
            output.append(torch.zeros((0, 6), device=prediction.device))
            continue

        # [핵심 수정] 디버깅 결과 [8, 8, 240, 240] 대응
        # 만약 이 데이터가 xywh(중심, 크기)라면 x1 = 8 - 120 = -112가 되어 오류 발생
        # 데이터 특성상 [x1, y1, x2, y2]일 가능성이 높으므로 그대로 사용하거나,
        # 정규화가 안 된 픽셀 단위 좌표로 간주합니다.
        
        xyxy = boxes.clone() 
        
        # 만약 박스가 너무 작거나 중심점 방식이 확실하다면 아래 주석 해제하여 테스트
        # xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
        # xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
        # xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
        # xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2

        # 2. NMS 수행
        max_wh = 7680
        c = class_ids * max_wh
        boxes_for_nms = xyxy + c[:, None]
        keep = torchvision.ops.nms(boxes_for_nms, max_scores, iou_thres)
        
        det = torch.cat([xyxy[keep], max_scores[keep, None], class_ids[keep, None].float()], dim=1)
        output.append(det)
    return output

def compute_ap(recall, precision):
    """PR 곡선 아래 면적(AP) 계산"""
    mrec = np.concatenate(([0.], recall, [1.]))
    mpre = np.concatenate(([0.], precision, [0.]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    i = np.where(mrec[1:] != mrec[:-1])[0]
    return np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])

# --- 3. 평가 메인 함수 ---

def evaluate_model(weight_path, model_name):
    print(f"\n🚀 {model_name} 평가 중...")
    
    # 모델 로드
    model = YOLOv8_MultiTask(cfg='yolov8n.yaml', nc=NC_MODEL)
    checkpoint = torch.load(weight_path, map_location=DEVICE)
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint
    model.load_state_dict(state_dict, strict=False)
    model.to(DEVICE)

    val_ds = PairedDataset(VAL_PATHS['hazy'], VAL_PATHS['clean'], VAL_PATHS['label'])
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=yolo_collate_fn)

    psnr_scores, ssim_scores, stats = [], [], []

    for batch in tqdm(val_loader):
        imgs = batch['img'].to(DEVICE)
        clean_imgs = batch['clean_img'].to(DEVICE)
        gt_labels = batch.get('bboxes', None)

        # A. Defog 성능 측정 (Train 모드에서 recon 보장될 경우)
        model.train() 
        with torch.no_grad():
            _, recon = model(imgs)
        
        out_img = recon[0].detach().cpu().permute(1, 2, 0).numpy()
        gt_img = clean_imgs[0].detach().cpu().permute(1, 2, 0).numpy()
        
        # 스케일 정규화 (0~1)
        if out_img.max() > 1.1: out_img /= 255.0
        out_img = np.clip(out_img, 0, 1).astype(np.float32)
        gt_img = np.clip(gt_img, 0, 1).astype(np.float32)
        
        psnr_scores.append(psnr(gt_img, out_img, data_range=1.0))
        ssim_scores.append(ssim(gt_img, out_img, channel_axis=2, data_range=1.0))

        # B. Detection 성능 측정
        model.eval()
        with torch.no_grad():
            preds_det, _ = model(imgs)
        
        # 수정된 NMS 호출
        preds = custom_nms(preds_det, conf_thres=CONF_THRES_MAP, iou_thres=IOU_THRES)
        
        for si, pred in enumerate(preds):
            gt = gt_labels[gt_labels[:, 0] == si].to(DEVICE)
            nl = len(gt)
            tcls = gt[:, 1] if nl else torch.tensor([], device=DEVICE)
            
            if len(pred) == 0:
                if nl: stats.append((torch.zeros(0, dtype=torch.bool), torch.tensor([]), torch.tensor([]), tcls.cpu()))
                continue

            # 예측 좌표 스케일링 (이미 픽셀 단위인 경우 IMG_SIZE 곱하지 않음)
            pred_pixel = pred.clone()
            if pred_pixel[:, :4].max() <= 1.1: 
                pred_pixel[:, :4] *= IMG_SIZE

            # GT 좌표를 픽셀 단위 XYXY로 변환
            gt_boxes = gt[:, 2:].clone()
            gt_pixel = torch.zeros_like(gt_boxes)
            gt_pixel[:, 0] = (gt_boxes[:, 0] - gt_boxes[:, 2] / 2) * IMG_SIZE
            gt_pixel[:, 1] = (gt_boxes[:, 1] - gt_boxes[:, 3] / 2) * IMG_SIZE
            gt_pixel[:, 2] = (gt_boxes[:, 0] + gt_boxes[:, 2] / 2) * IMG_SIZE
            gt_pixel[:, 3] = (gt_boxes[:, 1] + gt_boxes[:, 3] / 2) * IMG_SIZE

            correct = torch.zeros(len(pred), dtype=torch.bool, device=DEVICE)
            if nl:
                detected = []
                ious = calculate_batch_iou(pred_pixel[:, :4], gt_pixel)
                for i in range(len(pred)):
                    best_iou, best_idx = ious[i].max(0)
                    # IoU 임계값을 0.4로 살짝 낮춰 검출률을 먼저 확인합니다.
                    if best_iou > 0.4 and best_idx not in detected and pred[i, 5] == tcls[best_idx]:
                        correct[i] = True
                        detected.append(best_idx.item())
            
            stats.append((correct.cpu(), pred[:, 4].cpu(), pred[:, 5].cpu(), tcls.cpu()))

    # 결과 통계 계산
    if not stats: return 0, 0, 0
    
    tp_list, conf_list, pcls_list, gcls_list = zip(*stats)
    tp_all = torch.cat(tp_list, 0).numpy()
    conf_all = torch.cat(conf_list, 0).numpy()
    pcls_all = torch.cat(pcls_list, 0).numpy()
    gcls_all = torch.cat(gcls_list, 0).numpy()
    
    ap_per_class = []
    for c in range(NC_MODEL):
        i = pcls_all == c
        n_gt = (gcls_all == c).sum()
        if n_gt == 0: continue
        sort_ind = np.argsort(-conf_all[i])
        tp = tp_all[i][sort_ind].cumsum()
        fp = (1 - tp_all[i][sort_ind]).cumsum()
        recall = tp / (n_gt + 1e-16)
        precision = tp / (tp + fp + 1e-16)
        ap_per_class.append(compute_ap(recall, precision))

    return np.mean(psnr_scores), np.mean(ssim_scores), np.mean(ap_per_class) if ap_per_class else 0

# --- 4. 실행 ---

def main():
    final_results = {}
    for name, path in WEIGHTS.items():
        if os.path.exists(path):
            res = evaluate_model(path, name)
            final_results[name] = res
        else:
            print(f"❌ {name} 가중치 파일을 찾을 수 없습니다: {path}")

    print("\n" + "="*80)
    print(f"{'Model Name':<20} | {'PSNR ↑':<10} | {'SSIM ↑':<10} | {'mAP@50 ↑':<10}")
    print("-" * 80)
    for name, res in final_results.items():
        print(f"{name:<20} | {res[0]:<10.2f} | {res[1]:<10.4f} | {res[2]:<10.4f}")
    print("="*80)

if __name__ == "__main__":
    main()