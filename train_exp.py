import os
import math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from torch.cuda.amp import autocast, GradScaler
from types import SimpleNamespace

# [필독] Colab 실행 시 구글 드라이브 마운트 필수
# from google.colab import drive
# drive.mount('/content/drive')

from dataset import PairedDataset, yolo_collate_fn
from yolo_multitask import YOLOv8_MultiTask 
from ultralytics.utils.loss import v8DetectionLoss

# --- [1. 경로 및 설정 - 첫 번째 코드와 동일하게 수정됨] ---
DRIVE_PATH = "/content/drive/MyDrive/yolo_data"
BASE_CLEAN = os.path.join(DRIVE_PATH, "clean")
BASE_HAZE = os.path.join(DRIVE_PATH, "haze")

# 저장 및 로그 경로
SAVE_DIR = os.path.join(DRIVE_PATH, "weights/exp_decay_v5")
LOG_DIR = os.path.join(DRIVE_PATH, "runs/exp_decay_experiment")
os.makedirs(SAVE_DIR, exist_ok=True)

TRAIN_PATHS = {
    'hazy':  os.path.join(BASE_HAZE, "train"),
    'clean': os.path.join(BASE_CLEAN, "images", "train"),
    'label': os.path.join(BASE_CLEAN, "labels", "train")
}

# --- [2. 하이퍼파라미터] ---
EPOCHS = 50
BATCH_SIZE = 16 
LR = 0.001

# Lambda Decay 설정 (로컬 코드 로직 반영)
INITIAL_LAMBDA = 10.0 
DECAY_RATE = 0.92      
MIN_LAMBDA = 0.5       
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def main():
    # GPU 연산 최적화
    torch.backends.cudnn.benchmark = True
    writer = SummaryWriter(log_dir=LOG_DIR)

    # 1. 데이터셋 로드 (Data Pipeline 최적화 적용)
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
    # mAP@50 향상을 위한 가중치 설정
    model.args = SimpleNamespace(box=10.0, cls=1.0, dfl=1.5) 
    det_criterion = v8DetectionLoss(model)
    defog_criterion = nn.L1Loss() 
    
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    
    # Mixed Precision을 위한 Scaler
    scaler = GradScaler()

    # 4. Resume 로직 (끊겼을 때 대비)
    last_checkpoint = os.path.join(SAVE_DIR, "last.pt")
    start_epoch = 0
    if os.path.exists(last_checkpoint):
        ckpt = torch.load(last_checkpoint)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        print(f"🔄 {start_epoch} 에폭부터 학습을 재개합니다.")

    print(f"🚀 Lambda Decay 학습 시작 (AMP 적용 | Device: {DEVICE})")

    for epoch in range(start_epoch, EPOCHS):
        model.train()
        
        # 지수적 Lambda 감소 계산 로직
        current_lambda = max(INITIAL_LAMBDA * (DECAY_RATE ** epoch), MIN_LAMBDA)
        
        total_loss_avg = 0

        for batch_i, batch in enumerate(train_loader):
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

            # Mixed Precision Forward
            with autocast():
                preds_det, preds_defog = model(imgs)

                # Detection Loss
                loss_det, _ = det_criterion(preds_det, targets)
                loss_det_sum = loss_det.sum()

                # Defog Loss
                loss_defog = defog_criterion(preds_defog, clean_imgs)

                # Total Loss (Decay 적용)
                loss_total = loss_det_sum + (current_lambda * loss_defog)

            # Mixed Precision Backward
            scaler.scale(loss_total).backward()
            
            # Gradient Clipping
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            
            scaler.step(optimizer)
            scaler.update()

            total_loss_avg += loss_total.item()

            if batch_i % 20 == 0:
                print(f"Epoch [{epoch+1}/{EPOCHS}] Step [{batch_i}] | Lambda: {current_lambda:.2f} | Loss: {loss_total.item():.4f}")

        # 학습률 스케줄러 업데이트
        scheduler.step()
        
        avg_loss = total_loss_avg / len(train_loader)
        current_lr = scheduler.get_last_lr()[0]
        
        # Tensorboard 기록
        writer.add_scalar('Epoch/Loss_Total', avg_loss, epoch)
        writer.add_scalar('Epoch/Lambda', current_lambda, epoch)
        writer.add_scalar('Epoch/LR', current_lr, epoch)

        # 체크포인트 저장 (구글 드라이브)
        ckpt_state = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss
        }
        torch.save(ckpt_state, last_checkpoint)

        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, f"epoch_{epoch+1}.pt"))
            print(f"💾 {epoch+1} 에폭 모델 저장 완료")

    writer.close()
    print(f"✅ 학습 종료. 저장 폴더: {SAVE_DIR}")

if __name__ == '__main__':
    main()