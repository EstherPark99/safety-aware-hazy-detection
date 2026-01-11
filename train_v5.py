import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
from types import SimpleNamespace

# 기존 파일 import (환경에 맞게 경로 확인 필요)
from dataset import PairedDataset, yolo_collate_fn
from yolo_multitask import YOLOv8_MultiTask
from ultralytics.utils.loss import v8DetectionLoss

# --- [1. 경로 및 설정] ---
DRIVE_PATH = "/content/drive/MyDrive/yolo_data"
BASE_CLEAN = os.path.join(DRIVE_PATH, "clean")
BASE_HAZE = os.path.join(DRIVE_PATH, "haze")

SAVE_DIR = os.path.join(DRIVE_PATH, "weights/train_v5")
LOG_DIR = os.path.join(DRIVE_PATH, "runs/train_v5")
os.makedirs(SAVE_DIR, exist_ok=True)

TRAIN_PATHS = {
    'hazy':  os.path.join(BASE_HAZE, "train"),
    'clean': os.path.join(BASE_CLEAN, "images", "train"),
    'label': os.path.join(BASE_CLEAN, "labels", "train")
}

# --- [2. 하이퍼파라미터 최적화] ---
EPOCHS = 200
BATCH_SIZE = 16  # 속도가 빨라졌으므로 메모리 여유 시 32까지 증설 가능
LR = 0.001
LAMBDA_DEFOG = 1.0  # Detection 학습 방해 방지를 위해 하향 조정
BOX_WEIGHT = 2.0    # 객체 영역 강조는 유지하되 형상 왜곡 방지
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def main():
    # 고정 크기 입력(640x640)에 대한 연산 최적화 활성화
    torch.backends.cudnn.benchmark = True
    writer = SummaryWriter(log_dir=LOG_DIR)

    # 1. 데이터셋 로드 (Data Pipeline 최적화)
    train_ds = PairedDataset(TRAIN_PATHS['hazy'], TRAIN_PATHS['clean'], TRAIN_PATHS['label'])
    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=yolo_collate_fn, num_workers=4,
        pin_memory=True, persistent_workers=True
    )

    # 2. 모델 초기화
    model = YOLOv8_MultiTask(cfg='yolov8n.yaml', nc=2)
    model.to(DEVICE)

    # 3. Loss & Optimizer & Scheduler
    # mAP@50 정밀도 향상을 위해 box 가중치 상향 (7.5 -> 10.0)
    model.args = SimpleNamespace(box=10.0, cls=1.0, dfl=1.5) 
    det_criterion = v8DetectionLoss(model)
    defog_criterion = nn.L1Loss(reduction='none')
    
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    
    # Mixed Precision을 위한 Scaler 초기화
    scaler = GradScaler()

    # 4. Resume 로직
    last_checkpoint = os.path.join(SAVE_DIR, "last.pt")
    start_epoch = 0
    if os.path.exists(last_checkpoint):
        ckpt = torch.load(last_checkpoint)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        print(f"🔄 {start_epoch} 에폭부터 학습을 재개합니다.")

    print(f"🚀 v5 최적화 학습 시작 (AMP 적용 | Device: {DEVICE})")

    for epoch in range(start_epoch, EPOCHS):
        model.train()
        total_loss_avg = 0

        for batch_i, batch in enumerate(train_loader):
            # non_blocking=True로 데이터 전송 속도 향상
            imgs = batch['img'].to(DEVICE, non_blocking=True)
            clean_imgs = batch['clean_img'].to(DEVICE, non_blocking=True)
            bboxes = batch['bboxes']

            targets = {
                'batch_idx': bboxes[:, 0].to(DEVICE),
                'cls': bboxes[:, 1].view(-1, 1).to(DEVICE),
                'bboxes': bboxes[:, 2:].to(DEVICE),
                'img': imgs
            }

            optimizer.zero_grad()

            # --- [Mixed Precision Forward] ---
            with autocast():
                preds_det, preds_defog = model(imgs)

                # [기능 1] Detection Loss
                loss_det, _ = det_criterion(preds_det, targets)
                loss_det_sum = loss_det.sum()

                # [기능 2 & 3] Object-Aware Defog Loss
                mask = torch.ones_like(clean_imgs).to(DEVICE)
                h, w = clean_imgs.shape[2:]
                for box in bboxes:
                    b_idx = int(box[0])
                    x1 = max(0, int((box[2] - box[4]/2) * w))
                    y1 = max(0, int((box[3] - box[5]/2) * h))
                    x2 = min(w, int((box[2] + box[4]/2) * w))
                    y2 = min(h, int((box[3] + box[5]/2) * h))
                    mask[b_idx, :, y1:y2, x1:x2] = BOX_WEIGHT

                pixel_l1_loss = defog_criterion(preds_defog, clean_imgs)
                loss_defog_weighted = (pixel_l1_loss * mask).mean()

                loss_total = loss_det_sum + (LAMBDA_DEFOG * loss_defog_weighted)

            # --- [Mixed Precision Backward] ---
            scaler.scale(loss_total).backward()
            
            # Gradient Clipping (Scaler와 연동)
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            
            scaler.step(optimizer)
            scaler.update()

            total_loss_avg += loss_total.item()

        # 학습률 스케줄러 업데이트
        scheduler.step()
        
        avg_loss = total_loss_avg / len(train_loader)
        current_lr = scheduler.get_last_lr()[0]
        writer.add_scalar('Loss/Total', avg_loss, epoch)
        writer.add_scalar('LR', current_lr, epoch)

        # 체크포인트 저장
        ckpt_state = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss
        }
        torch.save(ckpt_state, last_checkpoint)

        if (epoch + 1) % 10 == 0:
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, f"epoch_{epoch+1}.pt"))
            print(f"💾 {epoch+1} 에폭 모델 별도 저장 완료")

        print(f"Epoch [{epoch+1}/{EPOCHS}] 완료 | Loss: {avg_loss:.4f} | LR: {current_lr:.6f}")

    writer.close()

if __name__ == '__main__':
    main()