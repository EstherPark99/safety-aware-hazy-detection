import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from types import SimpleNamespace

# 기존 파일 import
from dataset import PairedDataset, yolo_collate_fn
from yolo_multitask import YOLOv8_MultiTask
from ultralytics.utils.loss import v8DetectionLoss

# --- [수정 1: Google Drive 경로 설정] ---
# 논문용 데이터 보존을 위해 모든 결과물은 드라이브에 저장합니다.
DRIVE_PATH = "/content/drive/MyDrive/yolo_project"
BASE_CLEAN = os.path.join(DRIVE_PATH, "dataset/clean")
BASE_HAZE = os.path.join(DRIVE_PATH, "dataset/haze")

# 저장 경로 설정
SAVE_DIR = os.path.join(DRIVE_PATH, "weights/object_aware_v1")
LOG_DIR = os.path.join(DRIVE_PATH, "runs/object_aware_v1")
os.makedirs(SAVE_DIR, exist_ok=True)

TRAIN_PATHS = {
    'hazy':  os.path.join(BASE_HAZE, "train"),
    'clean': os.path.join(BASE_CLEAN, "images", "train"),
    'label': os.path.join(BASE_CLEAN, "labels", "train")
}

# 하이퍼파라미터
EPOCHS = 50
BATCH_SIZE = 16
LR = 0.001
LAMBDA_DEFOG = 5.0
BOX_WEIGHT = 5.0
SAVE_PERIOD = 10  # 10에폭마다 별도 저장
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

def main():
    writer = SummaryWriter(log_dir=LOG_DIR)

    # 1. 데이터셋 로드
    train_ds = PairedDataset(TRAIN_PATHS['hazy'], TRAIN_PATHS['clean'], TRAIN_PATHS['label'])
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              collate_fn=yolo_collate_fn, num_workers=4)

    # 2. 모델 초기화
    model = YOLOv8_MultiTask(cfg='yolov8n.yaml', nc=2)
    model.to(DEVICE)

    # 3. Loss & Optimizer
    model.args = SimpleNamespace(box=7.5, cls=0.5, dfl=1.5)
    det_criterion = v8DetectionLoss(model)
    defog_criterion = nn.L1Loss(reduction='none')
    optimizer = optim.Adam(model.parameters(), lr=LR)

    # --- [수정 2: Resume 로직] ---
    last_checkpoint = os.path.join(SAVE_DIR, "last.pt")
    start_epoch = 0
    if os.path.exists(last_checkpoint):
        ckpt = torch.load(last_checkpoint)
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        start_epoch = ckpt['epoch'] + 1
        print(f"🔄 {start_epoch} 에폭부터 학습을 재개합니다.")

    print(f"🚀 학습 시작 (Device: {DEVICE})")

    for epoch in range(start_epoch, EPOCHS):
        model.train()
        total_loss_avg = 0

        for batch_i, batch in enumerate(train_loader):
            imgs = batch['img'].to(DEVICE)
            clean_imgs = batch['clean_img'].to(DEVICE)
            bboxes = batch['bboxes']

            targets = {
                'batch_idx': bboxes[:, 0].to(DEVICE),
                'cls': bboxes[:, 1].view(-1, 1).to(DEVICE),
                'bboxes': bboxes[:, 2:].to(DEVICE),
                'img': imgs
            }

            optimizer.zero_grad()
            preds_det, preds_defog = model(imgs)

            # Detection Loss
            loss_det, _ = det_criterion(preds_det, targets)
            loss_det_sum = loss_det.sum()

            # Object-Aware Mask 생성
            mask = torch.ones_like(clean_imgs).to(DEVICE)
            h, w = clean_imgs.shape[2:]
            for box in bboxes:
                b_idx = int(box[0])
                x1 = max(0, int((box[2] - box[4]/2) * w))
                y1 = max(0, int((box[3] - box[5]/2) * h))
                x2 = min(w, int((box[2] + box[4]/2) * w))
                y2 = min(h, int((box[3] + box[5]/2) * h))
                mask[b_idx, :, y1:y2, x1:x2] = BOX_WEIGHT

            # Weighted Defog Loss
            pixel_l1_loss = defog_criterion(preds_defog, clean_imgs)
            loss_defog_weighted = (pixel_l1_loss * mask).mean()

            loss_total = loss_det_sum + (LAMBDA_DEFOG * loss_defog_weighted)
            loss_total.backward()
            optimizer.step()

            total_loss_avg += loss_total.item()

        # --- [수정 3: 논문용 모델 저장 전략] ---
        avg_loss = total_loss_avg / len(train_loader)
        writer.add_scalar('Loss/Total', avg_loss, epoch)
        
        # 매 에폭 마지막 상태 저장 (Resume용)
        ckpt_state = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_loss
        }
        torch.save(ckpt_state, last_checkpoint)

        # 주기적 저장 (나중에 val.py에서 에폭별 성능 비교용)
        if (epoch + 1) % SAVE_PERIOD == 0:
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, f"epoch_{epoch+1}.pt"))
            print(f"💾 {epoch+1} 에폭 모델 별도 저장 완료")

        print(f"Epoch [{epoch+1}/{EPOCHS}] 완료 | Avg Loss: {avg_loss:.4f}")

    writer.close()

if __name__ == '__main__':
    main()
