import torch
import torch.nn as nn
import torch.nn.functional as F
import os
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T
from torchvision.transforms import functional as TF

# --- PATHS ---
#Dataset 1
BASE_PATH = r"C:/Users/user/Downloads/Research/data_wound_seg/Dataset1/train"
BASE_PATH2 = r"C:/Users/user/Downloads/Research/data_wound_seg/Dataset1/validation"
#Dataset 2
# BASE_PATH = r"C:/Users/user/Downloads/Research/data_wound_seg/Dataset2/Foot Ulcer Segmentation Challenge/train"
# BASE_PATH2 = r"C:/Users/user/Downloads/Research/data_wound_seg/Dataset2/Foot Ulcer Segmentation Challenge/validation"
IMG_SIZE = (192, 192)

# train_img_dir = os.path.join(BASE_PATH, "images")
# train_mask_dir = os.path.join(BASE_PATH, "labels")
# test_img_dir = os.path.join(BASE_PATH2, "images")
# test_mask_dir = os.path.join(BASE_PATH2, "labels")

train_img_dir = os.path.join(BASE_PATH, "train_images")
train_mask_dir = os.path.join(BASE_PATH, "train_masks")
test_img_dir = os.path.join(BASE_PATH2, "test_images")
test_mask_dir = os.path.join(BASE_PATH2, "test_masks")


class WoundSegDataset(Dataset):
    def __init__(self, img_dir, mask_dir, img_size=(192, 192), augment=False):
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.img_size = img_size
        self.augment = augment
        self.filenames = sorted(os.listdir(img_dir))

        self.resize = T.Resize(img_size)
        self.to_tensor = T.ToTensor()
        self.color_jitter = T.ColorJitter(brightness=0.1, contrast=0.1)

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        fname = self.filenames[idx]
        img_path = os.path.join(self.img_dir, fname)
        mask_path = os.path.join(self.mask_dir, fname)

        # Load image & mask
        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path).convert("L")

        # Resize
        image = self.resize(image)
        mask = self.resize(mask)

        if self.augment:
            # Random flips
            if torch.rand(1) < 0.5:
                image = TF.hflip(image)
                mask = TF.hflip(mask)
            if torch.rand(1) < 0.5:
                image = TF.vflip(image)
                mask = TF.vflip(mask)
            # Random rotation
            angle = torch.randint(-15, 15, (1,)).item()
            image = TF.rotate(image, angle)
            mask = TF.rotate(mask, angle)
            # Random brightness/contrast
            image = self.color_jitter(image)

        # Convert to tensor
        image = self.to_tensor(image)
        mask = self.to_tensor(mask)
        mask = (mask > 0.5).float()

        return image, mask


# --- CREATE DATASETS ---
train_dataset = WoundSegDataset(train_img_dir, train_mask_dir, IMG_SIZE, augment=True)
test_dataset = WoundSegDataset(test_img_dir, test_mask_dir, IMG_SIZE, augment=False)

# --- CREATE DATALOADERS ---
train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=8, shuffle=False, num_workers=0)

# --- CHECK ---

print(f"✅ Train size: {len(train_dataset)} | Test size: {len(test_dataset)}")
#%%Model 1 (Novel Wound) https://doi.org/10.1016/j.eswa.2025.130607
# ==========================================
# 1. Komponen Dasar (Basic Blocks)
# ==========================================
import os
import time
import pandas as pd
import numpy as np
import torch
import torch.nn as nn

class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResidualConvBlock, self).__init__()
        self.match_channels = False
        if in_channels != out_channels:
            self.match_channels = True
            self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        residual = x
        if self.match_channels:
            residual = self.residual_conv(residual)
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += residual
        out = self.relu(out)
        return out

class ChannelAttentionModule(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttentionModule, self).__init__()
        reduced_channels = max(in_channels // reduction_ratio, 4)
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(in_channels, reduced_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(reduced_channels, in_channels, kernel_size=1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.shared_mlp(F.avg_pool2d(x, (x.size(2), x.size(3))))
        max_out = self.shared_mlp(F.max_pool2d(x, (x.size(2), x.size(3))))
        return self.sigmoid(avg_out + max_out)

class SpatialAttentionModule(nn.Module):
    def __init__(self, in_channels):
        super(SpatialAttentionModule, self).__init__()
        self.conv1x1 = nn.Conv2d(in_channels, in_channels // 2, kernel_size=1)
        self.branch3x3 = nn.Conv2d(in_channels // 2, 1, kernel_size=3, padding=1)
        self.branch5x5 = nn.Conv2d(in_channels // 2, 1, kernel_size=5, padding=2)
        self.branch7x7 = nn.Conv2d(in_channels // 2, 1, kernel_size=7, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        feat = self.conv1x1(x)
        out = self.branch3x3(feat) + self.branch5x5(feat) + self.branch7x7(feat)
        return self.sigmoid(out)

class HybridAttention(nn.Module):
    def __init__(self, in_channels):
        super(HybridAttention, self).__init__()
        self.cam = ChannelAttentionModule(in_channels)
        self.sam = SpatialAttentionModule(in_channels)

    def forward(self, x):
        res = x
        x = x * self.cam(x)
        x = x * self.sam(x)
        return x + res

class ConvLSTMCell(nn.Module):
    def __init__(self, input_dim, hidden_dim, kernel_size=3):
        super(ConvLSTMCell, self).__init__()
        self.hidden_dim = hidden_dim
        self.conv = nn.Conv2d(input_dim + hidden_dim, 4 * hidden_dim, kernel_size, padding=kernel_size//2)

    def forward(self, x, cur_state=None):
        if cur_state is None:
            # Pastikan tensor baru dibuat di device yang sama dengan input
            h = torch.zeros(x.size(0), self.hidden_dim, x.size(2), x.size(3), device=x.device)
            c = torch.zeros(x.size(0), self.hidden_dim, x.size(2), x.size(3), device=x.device)
        else:
            h, c = cur_state
        
        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)
        i, f, o, g = torch.split(gates, self.hidden_dim, dim=1)
        
        c_next = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h_next = torch.sigmoid(o) * torch.tanh(c_next)
        return h_next, c_next

# ==========================================
# 2. Main Model Class
# ==========================================

class DAML_SMP(nn.Module):
    def __init__(self, in_channels=3, classes=1):
        super(DAML_SMP, self).__init__()
        
        # Encoder
        self.enc1 = ResidualConvBlock(in_channels, 32)
        self.enc2 = ResidualConvBlock(32, 64)
        self.enc3 = ResidualConvBlock(64, 128)
        self.enc4 = ResidualConvBlock(128, 256)
        self.bottleneck = ResidualConvBlock(256, 512)
        self.pool = nn.MaxPool2d(2)

        # Decoder & Attention
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        
        self.att1 = HybridAttention(256)
        self.lstm1 = ConvLSTMCell(512 + 256, 256)
        self.dec1 = ResidualConvBlock(256, 256)

        self.att2 = HybridAttention(128)
        self.lstm2 = ConvLSTMCell(256 + 128, 128)
        self.dec2 = ResidualConvBlock(128, 128)

        self.att3 = HybridAttention(64)
        self.lstm3 = ConvLSTMCell(128 + 64, 64)
        self.dec3 = ResidualConvBlock(64, 64)

        self.att4 = HybridAttention(32)
        self.lstm4 = ConvLSTMCell(64 + 32, 32)
        self.dec4 = ResidualConvBlock(32, 32)

        self.final_conv = nn.Conv2d(32, classes, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        
        b = self.bottleneck(self.pool(e4))

        # Block 1
        d1 = torch.cat([self.up(b), self.att1(e4)], dim=1)
        h1, _ = self.lstm1(d1)
        d1 = self.dec1(h1)

        # Block 2
        d2 = torch.cat([self.up(d1), self.att2(e3)], dim=1)
        h2, _ = self.lstm2(d2)
        d2 = self.dec2(h2)

        # Block 3
        d3 = torch.cat([self.up(d2), self.att3(e2)], dim=1)
        h3, _ = self.lstm3(d3)
        d3 = self.dec3(h3)

        # Block 4
        d4 = torch.cat([self.up(d3), self.att4(e1)], dim=1)
        h4, _ = self.lstm4(d4)
        d4 = self.dec4(h4)

        return self.final_conv(d4) # Return Logits (Tanpa Sigmoid di sini)

# ==========================================
# 3. Training Script
# ==========================================

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = DAML_SMP(classes=1).to(device)

# ============================================================
# SEGMENTATION METRICS FOR PYTORCH BINARY SEGMENTATION
# ============================================================

def _unpack_batch(batch):
    """
    Mendukung DataLoader dengan format:
    1. (imgs, masks)
    2. (imgs, masks, paths)
    """
    if isinstance(batch, (list, tuple)):
        if len(batch) == 2:
            imgs, masks = batch
            paths = None
        elif len(batch) >= 3:
            imgs, masks, paths = batch[0], batch[1], batch[2]
        else:
            raise ValueError("Format batch tidak valid.")
    else:
        raise ValueError("Batch harus berupa tuple/list: (imgs, masks) atau (imgs, masks, paths).")

    return imgs, masks, paths


def normalize_mask_shape(masks, preds):
    """
    Pastikan shape mask sama dengan prediksi.
    Umumnya:
    preds: [B, 1, H, W]
    masks: [B, H, W] atau [B, 1, H, W]
    """
    if masks.ndim == 3:
        masks = masks.unsqueeze(1)

    masks = masks.float()

    if masks.shape[-2:] != preds.shape[-2:]:
        masks = torch.nn.functional.interpolate(
            masks,
            size=preds.shape[-2:],
            mode="nearest"
        )

    return masks


def calculate_binary_confusion(pred_bin, true_bin):
    """
    pred_bin dan true_bin harus bernilai 0/1.
    """
    pred_bin = pred_bin.bool()
    true_bin = true_bin.bool()

    tp = torch.logical_and(pred_bin, true_bin).sum().item()
    fp = torch.logical_and(pred_bin, torch.logical_not(true_bin)).sum().item()
    fn = torch.logical_and(torch.logical_not(pred_bin), true_bin).sum().item()
    tn = torch.logical_and(torch.logical_not(pred_bin), torch.logical_not(true_bin)).sum().item()

    return tp, fp, fn, tn


def metrics_from_confusion(tp, fp, fn, tn, eps=1e-7):
    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    specificity = (tn + eps) / (tn + fp + eps)
    accuracy = (tp + tn + eps) / (tp + tn + fp + fn + eps)

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "accuracy": accuracy
    }


def evaluate_segmentation_model_pytorch(
    model,
    data_loader,
    criterion=None,
    device="cuda",
    threshold=0.5,
    save_csv_path=None,
    model_name="DAML_SMP"
):
    """
    Evaluasi model segmentasi binary PyTorch.

    Output model diasumsikan berupa logits karena training memakai BCEWithLogitsLoss.
    """
    model.eval()

    total_loss = 0.0
    total_batches = 0

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    total_images = 0
    total_inference_time = 0.0

    per_image_rows = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            imgs, masks, paths = _unpack_batch(batch)

            imgs = imgs.to(device)
            masks = masks.to(device).float()

            start_time = time.time()
            logits = model(imgs)
            torch.cuda.synchronize() if device == "cuda" else None
            end_time = time.time()

            inference_time = end_time - start_time
            total_inference_time += inference_time

            masks = normalize_mask_shape(masks, logits)

            if criterion is not None:
                loss = criterion(logits, masks)
                total_loss += loss.item()
                total_batches += 1

            probs = torch.sigmoid(logits)
            pred_bin = (probs >= threshold).float()
            true_bin = (masks >= 0.5).float()

            tp, fp, fn, tn = calculate_binary_confusion(pred_bin, true_bin)

            total_tp += tp
            total_fp += fp
            total_fn += fn
            total_tn += tn

            batch_size = imgs.size(0)
            total_images += batch_size

            # Per-image metrics
            for i in range(batch_size):
                img_pred = pred_bin[i:i+1]
                img_true = true_bin[i:i+1]

                img_tp, img_fp, img_fn, img_tn = calculate_binary_confusion(img_pred, img_true)
                img_metrics = metrics_from_confusion(img_tp, img_fp, img_fn, img_tn)

                if paths is not None:
                    if isinstance(paths, (list, tuple)):
                        image_name = os.path.basename(str(paths[i]))
                    else:
                        image_name = str(paths)
                else:
                    image_name = f"batch_{batch_idx}_image_{i}"

                per_image_rows.append({
                    "model": model_name,
                    "image": image_name,
                    "threshold": threshold,
                    **img_metrics
                })

    dataset_metrics = metrics_from_confusion(total_tp, total_fp, total_fn, total_tn)

    avg_loss = total_loss / max(total_batches, 1) if criterion is not None else None
    avg_inference_time = total_inference_time / max(total_images, 1)

    result = {
        "model": model_name,
        "threshold": threshold,
        "loss": avg_loss,
        **dataset_metrics,
        "avg_inference_time_sec_per_image": avg_inference_time,
        "num_images": total_images
    }

    print("\n================ EVALUATION RESULT ================")
    print(f"Model        : {model_name}")
    print(f"Threshold    : {threshold:.2f}")

    if avg_loss is not None:
        print(f"Loss         : {avg_loss:.4f}")

    print(f"Dice         : {result['dice']:.4f}")
    print(f"IoU          : {result['iou']:.4f}")
    print(f"Precision    : {result['precision']:.4f}")
    print(f"Recall       : {result['recall']:.4f}")
    print(f"Specificity  : {result['specificity']:.4f}")
    print(f"Accuracy     : {result['accuracy']:.4f}")
    print(f"Inference    : {result['avg_inference_time_sec_per_image']:.6f} sec/image")
    print(f"Total Images : {result['num_images']}")

    df_per_image = pd.DataFrame(per_image_rows)

    if save_csv_path is not None:
        os.makedirs(os.path.dirname(save_csv_path), exist_ok=True)

        summary_csv = save_csv_path
        per_image_csv = save_csv_path.replace(".csv", "_per_image.csv")

        pd.DataFrame([result]).to_csv(summary_csv, index=False)
        df_per_image.to_csv(per_image_csv, index=False)

        print(f"\nSummary metrics saved to   : {summary_csv}")
        print(f"Per-image metrics saved to : {per_image_csv}")

    return result, df_per_image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DAML_SMP(classes=1).to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=1e-5
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=10
)

EPOCHS = 150
THRESHOLD = 0.5

save_dir = "comparative_model_1_results"
os.makedirs(save_dir, exist_ok=True)

best_model_path = os.path.join(save_dir, "Comparative_model_1_dataset1_new_best.pth")
last_model_path = os.path.join(save_dir, "Comparative_model_1_dataset1_new_last.pth")

train_losses = []
val_losses = []
history_rows = []

best_dice = -1.0


for epoch in range(EPOCHS):
    start_time = time.time()

    # ========================================================
    # TRAINING
    # ========================================================
    model.train()
    running_loss = 0.0

    for batch in train_loader:
        imgs, masks, _ = _unpack_batch(batch)

        imgs = imgs.to(device)
        masks = masks.to(device).float()

        optimizer.zero_grad()

        logits = model(imgs)
        masks = normalize_mask_shape(masks, logits)

        loss = criterion(logits, masks)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)
    train_losses.append(train_loss)

    # ========================================================
    # VALIDATION WITH SAME METRICS
    # ========================================================
    val_result, _ = evaluate_segmentation_model_pytorch(
        model=model,
        data_loader=test_loader,
        criterion=criterion,
        device=device,
        threshold=THRESHOLD,
        save_csv_path=None,
        model_name="DAML_SMP_validation"
    )

    val_loss = val_result["loss"]
    val_losses.append(val_loss)

    scheduler.step()

    epoch_duration = time.time() - start_time

    current_dice = val_result["dice"]

    if current_dice > best_dice:
        best_dice = current_dice
        torch.save(model.state_dict(), best_model_path)
        best_status = "Best model updated"
    else:
        best_status = ""

    history_rows.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "dice": val_result["dice"],
        "iou": val_result["iou"],
        "precision": val_result["precision"],
        "recall": val_result["recall"],
        "specificity": val_result["specificity"],
        "accuracy": val_result["accuracy"],
        "avg_inference_time_sec_per_image": val_result["avg_inference_time_sec_per_image"],
        "epoch_time_sec": epoch_duration,
        "lr": optimizer.param_groups[0]["lr"]
    })

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Dice: {val_result['dice']:.4f} | "
        f"IoU: {val_result['iou']:.4f} | "
        f"Precision: {val_result['precision']:.4f} | "
        f"Recall: {val_result['recall']:.4f} | "
        f"Acc: {val_result['accuracy']:.4f} | "
        f"Time: {epoch_duration:.2f}s | "
        f"{best_status}"
    )


# Save last model
torch.save(model.state_dict(), last_model_path)

# Save training history
history_df = pd.DataFrame(history_rows)
history_csv = os.path.join(save_dir, "Comparative_model_1_training_history.csv")
history_df.to_csv(history_csv, index=False)

print("\nTraining completed.")
print(f"Best model saved at : {best_model_path}")
print(f"Last model saved at : {last_model_path}")
print(f"History saved at    : {history_csv}")

#%%
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
from thop import profile, clever_format

# ============================================================
# SAVE TEST IMAGE RESULTS FOR PYTORCH SEGMENTATION
# ============================================================

def tensor_to_numpy_image(img_tensor, mean=None, std=None):
    """
    Convert tensor image [C,H,W] ke numpy image [H,W,C].
    Jika memakai ImageNet normalization, isi mean dan std.
    """
    img = img_tensor.detach().cpu().float()

    if img.ndim == 4:
        img = img[0]

    # [C,H,W] -> [H,W,C]
    img = img.permute(1, 2, 0).numpy()

    if mean is not None and std is not None:
        mean = np.array(mean).reshape(1, 1, 3)
        std = np.array(std).reshape(1, 1, 3)
        img = img * std + mean

    img = np.clip(img, 0, 1)
    return img


def tensor_to_numpy_mask(mask_tensor):
    """
    Convert mask tensor [1,H,W] atau [H,W] ke numpy [H,W].
    """
    mask = mask_tensor.detach().cpu().float()

    if mask.ndim == 4:
        mask = mask[0]

    if mask.ndim == 3:
        mask = mask.squeeze(0)

    mask = mask.numpy()
    mask = np.clip(mask, 0, 1)
    return mask


def create_overlay_image(image_np, mask_np, alpha=0.45):
    """
    Overlay mask merah di atas original image.
    image_np: [H,W,3], range 0-1
    mask_np : [H,W], range 0/1
    """
    image_np = np.clip(image_np, 0, 1)

    overlay = image_np.copy()
    red_mask = np.zeros_like(image_np)
    red_mask[..., 0] = 1.0

    mask_bool = mask_np > 0.5
    overlay[mask_bool] = (
        (1 - alpha) * image_np[mask_bool] +
        alpha * red_mask[mask_bool]
    )

    overlay = np.clip(overlay, 0, 1)
    return overlay


def save_test_image_results_pytorch(
    model,
    data_loader,
    device,
    output_dir,
    threshold=0.5,
    max_save=None,
    model_name="DAML_SMP",
    mean=None,
    std=None
):
    """
    Menyimpan hasil visual test image:
    original, ground truth, prediction, probability map, overlay, comparison.

    Catatan:
    - Model diasumsikan output logits.
    - Karena training memakai BCEWithLogitsLoss, prediksi harus melewati sigmoid.
    """

    model.eval()

    pred_dir = os.path.join(output_dir, "pred_masks")
    gt_dir = os.path.join(output_dir, "gt_masks")
    prob_dir = os.path.join(output_dir, "prob_maps")
    overlay_dir = os.path.join(output_dir, "overlays")
    comparison_dir = os.path.join(output_dir, "comparison")

    for d in [pred_dir, gt_dir, prob_dir, overlay_dir, comparison_dir]:
        os.makedirs(d, exist_ok=True)

    saved_count = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            imgs, masks, paths = _unpack_batch(batch)

            imgs = imgs.to(device)
            masks = masks.to(device).float()

            logits = model(imgs)
            masks = normalize_mask_shape(masks, logits)

            probs = torch.sigmoid(logits)
            preds = (probs >= threshold).float()

            batch_size = imgs.size(0)

            for i in range(batch_size):
                if max_save is not None and saved_count >= max_save:
                    print(f"\nSaved {saved_count} test image results to: {output_dir}")
                    return

                img_np = tensor_to_numpy_image(
                    imgs[i],
                    mean=mean,
                    std=std
                )

                gt_np = tensor_to_numpy_mask(masks[i])
                prob_np = tensor_to_numpy_mask(probs[i])
                pred_np = tensor_to_numpy_mask(preds[i])

                if paths is not None:
                    if isinstance(paths, (list, tuple)):
                        base_name = os.path.splitext(os.path.basename(str(paths[i])))[0]
                    else:
                        base_name = f"batch_{batch_idx}_image_{i}"
                else:
                    base_name = f"batch_{batch_idx}_image_{i}"

                # Save GT mask
                gt_save = (gt_np * 255).astype(np.uint8)
                Image.fromarray(gt_save).save(
                    os.path.join(gt_dir, f"{base_name}_gt.png")
                )

                # Save prediction mask
                pred_save = (pred_np * 255).astype(np.uint8)
                Image.fromarray(pred_save).save(
                    os.path.join(pred_dir, f"{base_name}_pred.png")
                )

                # Save probability map
                prob_save = (prob_np * 255).astype(np.uint8)
                Image.fromarray(prob_save).save(
                    os.path.join(prob_dir, f"{base_name}_prob.png")
                )

                # Save overlay
                overlay_np = create_overlay_image(img_np, pred_np, alpha=0.45)
                overlay_save = (overlay_np * 255).astype(np.uint8)
                Image.fromarray(overlay_save).save(
                    os.path.join(overlay_dir, f"{base_name}_overlay.png")
                )

                # Save comparison figure
                plt.figure(figsize=(16, 4))

                plt.subplot(1, 5, 1)
                plt.imshow(img_np)
                plt.title("Original Image")
                plt.axis("off")

                plt.subplot(1, 5, 2)
                plt.imshow(gt_np, cmap="gray")
                plt.title("Ground Truth")
                plt.axis("off")

                plt.subplot(1, 5, 3)
                plt.imshow(prob_np, cmap="gray")
                plt.title("Probability Map")
                plt.axis("off")

                plt.subplot(1, 5, 4)
                plt.imshow(pred_np, cmap="gray")
                plt.title(f"Prediction\nThreshold={threshold}")
                plt.axis("off")

                plt.subplot(1, 5, 5)
                plt.imshow(overlay_np)
                plt.title("Prediction Overlay")
                plt.axis("off")

                plt.suptitle(f"{model_name} - {base_name}", fontsize=14)
                plt.tight_layout()

                comparison_path = os.path.join(
                    comparison_dir,
                    f"{base_name}_comparison.png"
                )

                plt.savefig(comparison_path, dpi=300, bbox_inches="tight")
                plt.close()

                saved_count += 1

    print(f"\nSaved {saved_count} test image results to: {output_dir}")
    
def calculate_flops_pytorch(model, input_size=(3, 224, 224), device="cuda"):
    model.eval()
    model.to(device)

    dummy_input = torch.randn(1, *input_size).to(device)

    macs, params = profile(
        model,
        inputs=(dummy_input,),
        verbose=False
    )

    flops = 2 * macs

    macs_fmt, flops_fmt, params_fmt = clever_format(
        [macs, flops, params],
        "%.4f"
    )

    print("\n================ MODEL COMPLEXITY ================")
    print(f"Input size : {dummy_input.shape}")
    print(f"MACs       : {macs_fmt}")
    print(f"FLOPs      : {flops_fmt}")
    print(f"Params     : {params_fmt}")
    print("==================================================")

    return {
        "macs": macs,
        "flops": flops,
        "params": params,
        "macs_readable": macs_fmt,
        "flops_readable": flops_fmt,
        "params_readable": params_fmt
    }

    
# ============================================================
# FINAL TEST EVALUATION USING BEST MODEL
# ============================================================

best_model = DAML_SMP(classes=1).to(device)
best_model.load_state_dict(torch.load(best_model_path, map_location=device))
best_model.eval()

final_summary_csv = os.path.join(
    save_dir,
    "Comparative_model_1_final_test_metrics.csv"
)

final_result, final_per_image_df = evaluate_segmentation_model_pytorch(
    model=best_model,
    data_loader=test_loader,
    criterion=criterion,
    device=device,
    threshold=THRESHOLD,
    save_csv_path=final_summary_csv,
    model_name="DAML_SMP"
)

# ============================================================
# SAVE FINAL TEST IMAGE RESULTS
# ============================================================

test_image_output_dir = os.path.join(
    save_dir,
    "test_images"
)

save_test_image_results_pytorch(
    model=best_model,
    data_loader=test_loader,
    device=device,
    output_dir=test_image_output_dir,
    threshold=THRESHOLD,
    max_save=None,
    model_name="DAML_SMP",
    mean=None,
    std=None
)

complexity = calculate_flops_pytorch(
    model=best_model,
    input_size=(3, 224, 224),
    device=device
)

flops_csv = os.path.join(save_dir, "Comparative_model_1_flops_params.csv")

pd.DataFrame([{
    "model": "DAML_SMP",
    "input_size": "3x224x224",
    "macs": complexity["macs"],
    "flops": complexity["flops"],
    "params": complexity["params"],
    "macs_readable": complexity["macs_readable"],
    "flops_readable": complexity["flops_readable"],
    "params_readable": complexity["params_readable"]
}]).to_csv(flops_csv, index=False)

print(f"FLOPs and params saved to: {flops_csv}")

print("\n================ FINAL TEST SUMMARY ================")
print(final_result)
print(f"\nTest image results saved at: {test_image_output_dir}")
    
print(f"Last model saved at : {last_model_path}")
print(f"History saved at    : {history_csv}")
#%%Model 2 (FuSegNet) https://doi.org/10.1016/j.bspc.2024.106057
import os
import time
import random
import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


# ============================================================
# DAML-SMP MODEL - CORRECTED FOR BCEWithLogitsLoss
# ============================================================

class ConvBnRelu(nn.Module):
    """
    Corrected order: Conv -> BN -> ReLU.
    This is usually more stable than Conv -> ReLU -> BN.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x


class cSE_Module(nn.Module):
    def __init__(self, in_channels, reduction=16):
        super().__init__()
        hidden = max(in_channels // reduction, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_channels, hidden, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden, in_channels, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        w = self.avg_pool(x)
        w = self.fc1(w)
        w = self.relu(w)
        w = self.fc2(w)
        w = self.sigmoid(w)
        return x * w


class sSE_Module(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 1, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        w = self.conv(x)
        w = self.sigmoid(w)
        return x * w


class P_scSE_Module(nn.Module):
    def __init__(self, in_channels, reduction=16, shorted=False):
        super().__init__()
        self.cSE = cSE_Module(in_channels, reduction)
        self.sSE = sSE_Module(in_channels)
        self.shorted = shorted

    def forward(self, x):
        attention_out = self.cSE(x) + self.sSE(x)
        if self.shorted:
            return x + attention_out
        return attention_out


class EncoderBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = ConvBnRelu(in_channels, out_channels)
        self.conv2 = ConvBnRelu(out_channels, out_channels)
        self.pool = nn.MaxPool2d(2, 2)

    def forward(self, x):
        s = self.conv1(x)
        s = self.conv2(s)
        p = self.pool(s)
        return s, p


class DAML_SMP(nn.Module):
    """
    IMPORTANT:
    This version returns raw logits, not sigmoid probabilities.
    Use this version with nn.BCEWithLogitsLoss().
    """
    def __init__(self, classes=1):
        super().__init__()

        self.enc1 = EncoderBlock(3, 64)
        self.enc2 = EncoderBlock(64, 128)
        self.enc3 = EncoderBlock(128, 256)
        self.enc4 = EncoderBlock(256, 512)

        self.bottleneck_conv = ConvBnRelu(512, 512)
        self.bottleneck_scse = P_scSE_Module(512, shorted=True)

        self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.scse1 = P_scSE_Module(1024, shorted=False)
        self.dec1 = ConvBnRelu(1024, 256)

        self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.scse2 = P_scSE_Module(512, shorted=False)
        self.dec2 = ConvBnRelu(512, 128)

        self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.scse3 = P_scSE_Module(256, shorted=False)
        self.dec3 = ConvBnRelu(256, 64)

        self.up4 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.scse4 = P_scSE_Module(128, shorted=False)
        self.dec4 = ConvBnRelu(128, 32)

        self.final_scse = P_scSE_Module(32, shorted=True)
        self.final_conv1 = ConvBnRelu(32, 16)
        self.final_conv2 = nn.Conv2d(16, classes, kernel_size=3, padding=1)

    @staticmethod
    def _match_size(x, ref):
        """Safety resize if skip and decoder sizes differ by 1 pixel."""
        if x.shape[-2:] != ref.shape[-2:]:
            x = F.interpolate(x, size=ref.shape[-2:], mode="bilinear", align_corners=True)
        return x

    def forward(self, x):
        s1, p1 = self.enc1(x)
        s2, p2 = self.enc2(p1)
        s3, p3 = self.enc3(p2)
        s4, p4 = self.enc4(p3)

        b = self.bottleneck_conv(p4)
        b = self.bottleneck_scse(b)

        d1 = self.up1(b)
        d1 = self._match_size(d1, s4)
        d1 = torch.cat([d1, s4], dim=1)
        d1 = self.scse1(d1)
        d1 = self.dec1(d1)

        d2 = self.up2(d1)
        d2 = self._match_size(d2, s3)
        d2 = torch.cat([d2, s3], dim=1)
        d2 = self.scse2(d2)
        d2 = self.dec2(d2)

        d3 = self.up3(d2)
        d3 = self._match_size(d3, s2)
        d3 = torch.cat([d3, s2], dim=1)
        d3 = self.scse3(d3)
        d3 = self.dec3(d3)

        d4 = self.up4(d3)
        d4 = self._match_size(d4, s1)
        d4 = torch.cat([d4, s1], dim=1)
        d4 = self.scse4(d4)
        d4 = self.dec4(d4)

        out = self.final_scse(d4)
        out = self.final_conv1(out)
        logits = self.final_conv2(out)
        return logits


# ============================================================
# BATCH AND MASK UTILITIES
# ============================================================

def _unpack_batch(batch):
    if isinstance(batch, (list, tuple)):
        if len(batch) == 2:
            imgs, masks = batch
            paths = None
        elif len(batch) >= 3:
            imgs, masks, paths = batch[0], batch[1], batch[2]
        else:
            raise ValueError("Format batch tidak valid.")
    else:
        raise ValueError("Batch harus berupa tuple/list: (imgs, masks) atau (imgs, masks, paths).")

    return imgs, masks, paths


def prepare_masks_for_bce(masks, preds):
    """
    Prepare ground-truth masks for BCEWithLogitsLoss.

    Output:
    - shape same spatial size as preds
    - float tensor
    - binary values 0/1
    """
    if masks.ndim == 3:
        masks = masks.unsqueeze(1)

    masks = masks.float()

    if masks.shape[-2:] != preds.shape[-2:]:
        masks = F.interpolate(masks, size=preds.shape[-2:], mode="nearest")

    # Handle masks loaded as 0/255 or 0/1.
    max_val = float(masks.detach().max().item()) if masks.numel() > 0 else 1.0
    if max_val > 1.0:
        masks = (masks > 127.0).float()
    else:
        masks = (masks > 0.5).float()

    return masks


def debug_prediction_distribution(model, data_loader, device, threshold=0.5, n_batches=1):
    """
    Use this to verify whether predictions collapse to all foreground or all background.
    """
    model.eval()
    rows = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            if batch_idx >= n_batches:
                break

            imgs, masks, _ = _unpack_batch(batch)
            imgs = imgs.to(device)
            masks = masks.to(device).float()

            logits = model(imgs)
            masks = prepare_masks_for_bce(masks, logits)
            probs = torch.sigmoid(logits)
            pred_bin = (probs >= threshold).float()

            rows.append({
                "batch": batch_idx,
                "logit_min": float(logits.min().item()),
                "logit_mean": float(logits.mean().item()),
                "logit_max": float(logits.max().item()),
                "prob_min": float(probs.min().item()),
                "prob_mean": float(probs.mean().item()),
                "prob_max": float(probs.max().item()),
                "pred_positive_ratio": float(pred_bin.mean().item()),
                "gt_positive_ratio": float(masks.mean().item()),
            })

    df = pd.DataFrame(rows)
    print("\n================ PREDICTION DEBUG ================")
    print(df)
    return df


# ============================================================
# METRICS
# ============================================================

def calculate_binary_confusion(pred_bin, true_bin):
    pred_bin = pred_bin.bool()
    true_bin = true_bin.bool()

    tp = torch.logical_and(pred_bin, true_bin).sum().item()
    fp = torch.logical_and(pred_bin, torch.logical_not(true_bin)).sum().item()
    fn = torch.logical_and(torch.logical_not(pred_bin), true_bin).sum().item()
    tn = torch.logical_and(torch.logical_not(pred_bin), torch.logical_not(true_bin)).sum().item()

    return tp, fp, fn, tn


def metrics_from_confusion(tp, fp, fn, tn, eps=1e-7):
    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    specificity = (tn + eps) / (tn + fp + eps)
    accuracy = (tp + tn + eps) / (tp + tn + fp + fn + eps)

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "accuracy": accuracy,
    }


def evaluate_segmentation_model_pytorch(
    model,
    data_loader,
    criterion=None,
    device="cuda",
    threshold=0.5,
    save_csv_path=None,
    model_name="DAML_SMP",
):
    """
    Evaluation for binary segmentation model that outputs raw logits.
    """
    model.eval()

    total_loss = 0.0
    total_batches = 0
    total_tp, total_fp, total_fn, total_tn = 0, 0, 0, 0
    total_images = 0
    total_inference_time = 0.0
    per_image_rows = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            imgs, masks, paths = _unpack_batch(batch)

            imgs = imgs.to(device)
            masks = masks.to(device).float()

            if device.type == "cuda":
                torch.cuda.synchronize()
            start_time = time.time()

            logits = model(imgs)

            if device.type == "cuda":
                torch.cuda.synchronize()
            end_time = time.time()

            total_inference_time += (end_time - start_time)

            masks = prepare_masks_for_bce(masks, logits)

            if criterion is not None:
                loss = criterion(logits, masks)
                total_loss += loss.item()
                total_batches += 1

            probs = torch.sigmoid(logits)
            pred_bin = (probs >= threshold).float()
            true_bin = masks

            tp, fp, fn, tn = calculate_binary_confusion(pred_bin, true_bin)
            total_tp += tp
            total_fp += fp
            total_fn += fn
            total_tn += tn

            batch_size = imgs.size(0)
            total_images += batch_size

            for i in range(batch_size):
                img_tp, img_fp, img_fn, img_tn = calculate_binary_confusion(
                    pred_bin[i:i + 1], true_bin[i:i + 1]
                )
                img_metrics = metrics_from_confusion(img_tp, img_fp, img_fn, img_tn)

                if paths is not None and isinstance(paths, (list, tuple)):
                    image_name = os.path.basename(str(paths[i]))
                else:
                    image_name = f"batch_{batch_idx}_image_{i}"

                per_image_rows.append({
                    "model": model_name,
                    "image": image_name,
                    "threshold": threshold,
                    **img_metrics,
                })

    dataset_metrics = metrics_from_confusion(total_tp, total_fp, total_fn, total_tn)
    avg_loss = total_loss / max(total_batches, 1) if criterion is not None else None
    avg_inference_time = total_inference_time / max(total_images, 1)

    result = {
        "model": model_name,
        "threshold": threshold,
        "loss": avg_loss,
        **dataset_metrics,
        "avg_inference_time_sec_per_image": avg_inference_time,
        "num_images": total_images,
    }

    print("\n================ EVALUATION RESULT ================")
    print(f"Model        : {model_name}")
    print(f"Threshold    : {threshold:.2f}")
    if avg_loss is not None:
        print(f"Loss         : {avg_loss:.4f}")
    print(f"Dice         : {result['dice']:.4f}")
    print(f"IoU          : {result['iou']:.4f}")
    print(f"Precision    : {result['precision']:.4f}")
    print(f"Recall       : {result['recall']:.4f}")
    print(f"Specificity  : {result['specificity']:.4f}")
    print(f"Accuracy     : {result['accuracy']:.4f}")
    print(f"Inference    : {result['avg_inference_time_sec_per_image']:.6f} sec/image")
    print(f"Total Images : {result['num_images']}")

    df_per_image = pd.DataFrame(per_image_rows)

    if save_csv_path is not None:
        save_dirname = os.path.dirname(save_csv_path)
        if save_dirname:
            os.makedirs(save_dirname, exist_ok=True)

        summary_csv = save_csv_path
        per_image_csv = save_csv_path.replace(".csv", "_per_image.csv")

        pd.DataFrame([result]).to_csv(summary_csv, index=False)
        df_per_image.to_csv(per_image_csv, index=False)

        print(f"\nSummary metrics saved to   : {summary_csv}")
        print(f"Per-image metrics saved to : {per_image_csv}")

    return result, df_per_image


# ============================================================
# TRAINING LOOP
# ============================================================

def train_daml_smp(
    train_loader,
    val_loader,
    epochs=150,
    lr=1e-4,
    weight_decay=1e-5,
    threshold=0.5,
    save_dir="comparative_model_2_results",
    model_name="DAML_SMP",
    seed=42,
):
    set_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DAML_SMP(classes=1).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

    os.makedirs(save_dir, exist_ok=True)
    best_model_path = os.path.join(save_dir, f"{model_name}_best.pth")
    last_model_path = os.path.join(save_dir, f"{model_name}_last.pth")
    history_csv = os.path.join(save_dir, f"{model_name}_training_history.csv")

    best_dice = -1.0
    history_rows = []

    for epoch in range(epochs):
        start_time = time.time()
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            imgs, masks, _ = _unpack_batch(batch)
            imgs = imgs.to(device)
            masks = masks.to(device).float()

            optimizer.zero_grad(set_to_none=True)
            logits = model(imgs)
            masks = prepare_masks_for_bce(masks, logits)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / max(len(train_loader), 1)

        val_result, _ = evaluate_segmentation_model_pytorch(
            model=model,
            data_loader=val_loader,
            criterion=criterion,
            device=device,
            threshold=threshold,
            save_csv_path=None,
            model_name=f"{model_name}_validation",
        )

        scheduler.step()
        epoch_duration = time.time() - start_time

        current_dice = val_result["dice"]
        if current_dice > best_dice:
            best_dice = current_dice
            torch.save(model.state_dict(), best_model_path)
            best_status = "Best model updated"
        else:
            best_status = ""

        history_rows.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_result["loss"],
            "dice": val_result["dice"],
            "iou": val_result["iou"],
            "precision": val_result["precision"],
            "recall": val_result["recall"],
            "specificity": val_result["specificity"],
            "accuracy": val_result["accuracy"],
            "avg_inference_time_sec_per_image": val_result["avg_inference_time_sec_per_image"],
            "epoch_time_sec": epoch_duration,
            "lr": optimizer.param_groups[0]["lr"],
        })

        print(
            f"Epoch [{epoch + 1}/{epochs}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_result['loss']:.4f} | "
            f"Dice: {val_result['dice']:.4f} | "
            f"IoU: {val_result['iou']:.4f} | "
            f"Precision: {val_result['precision']:.4f} | "
            f"Recall: {val_result['recall']:.4f} | "
            f"Specificity: {val_result['specificity']:.4f} | "
            f"Acc: {val_result['accuracy']:.4f} | "
            f"Time: {epoch_duration:.2f}s | {best_status}"
        )

        # Optional debug every 10 epochs or first epoch.
        if epoch == 0 or (epoch + 1) % 10 == 0:
            debug_prediction_distribution(model, val_loader, device, threshold=threshold, n_batches=1)

    torch.save(model.state_dict(), last_model_path)
    pd.DataFrame(history_rows).to_csv(history_csv, index=False)

    print("\nTraining completed.")
    print(f"Best model saved at : {best_model_path}")
    print(f"Last model saved at : {last_model_path}")
    print(f"History saved at    : {history_csv}")

    return model, best_model_path, history_csv


# ============================================================
# EXAMPLE USAGE
# ============================================================

model, best_model_path, history_csv = train_daml_smp(
    train_loader=train_loader,
    val_loader=test_loader,
    epochs=150,
    threshold=0.5,
    save_dir="comparative_model_2_results",
    model_name="DAML_SMP",
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
best_model = DAML_SMP(classes=1).to(device)
best_model.load_state_dict(torch.load(best_model_path, map_location=device))
criterion = nn.BCEWithLogitsLoss()

final_result, final_per_image = evaluate_segmentation_model_pytorch(
    model=best_model,
    data_loader=test_loader,
    criterion=criterion,
    device=device,
    threshold=0.5,
    save_csv_path=os.path.join("comparative_model_2_results", "DAML_SMP_final_test_metrics.csv"),
    model_name="DAML_SMP",
)

#%%
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
from thop import profile, clever_format

# ============================================================
# SAVE TEST IMAGE RESULTS FOR PYTORCH SEGMENTATION
# ============================================================

def tensor_to_numpy_image(img_tensor, mean=None, std=None):
    """
    Convert tensor image [C,H,W] ke numpy image [H,W,C].
    Jika memakai ImageNet normalization, isi mean dan std.
    """
    img = img_tensor.detach().cpu().float()

    if img.ndim == 4:
        img = img[0]

    # [C,H,W] -> [H,W,C]
    img = img.permute(1, 2, 0).numpy()

    if mean is not None and std is not None:
        mean = np.array(mean).reshape(1, 1, 3)
        std = np.array(std).reshape(1, 1, 3)
        img = img * std + mean

    img = np.clip(img, 0, 1)
    return img


def tensor_to_numpy_mask(mask_tensor):
    """
    Convert mask tensor [1,H,W] atau [H,W] ke numpy [H,W].
    """
    mask = mask_tensor.detach().cpu().float()

    if mask.ndim == 4:
        mask = mask[0]

    if mask.ndim == 3:
        mask = mask.squeeze(0)

    mask = mask.numpy()
    mask = np.clip(mask, 0, 1)
    return mask


def create_overlay_image(image_np, mask_np, alpha=0.45):
    """
    Overlay mask merah di atas original image.
    image_np: [H,W,3], range 0-1
    mask_np : [H,W], range 0/1
    """
    image_np = np.clip(image_np, 0, 1)

    overlay = image_np.copy()
    red_mask = np.zeros_like(image_np)
    red_mask[..., 0] = 1.0

    mask_bool = mask_np > 0.5
    overlay[mask_bool] = (
        (1 - alpha) * image_np[mask_bool] +
        alpha * red_mask[mask_bool]
    )

    overlay = np.clip(overlay, 0, 1)
    return overlay

def normalize_mask_shape(masks, preds):
    """
    Pastikan shape mask sama dengan prediksi.
    Umumnya:
    preds: [B, 1, H, W]
    masks: [B, H, W] atau [B, 1, H, W]
    """
    if masks.ndim == 3:
        masks = masks.unsqueeze(1)

    masks = masks.float()

    if masks.shape[-2:] != preds.shape[-2:]:
        masks = torch.nn.functional.interpolate(
            masks,
            size=preds.shape[-2:],
            mode="nearest"
        )

    return masks

def save_test_image_results_pytorch(
    model,
    data_loader,
    device,
    output_dir,
    threshold=0.5,
    max_save=None,
    model_name="DAML_SMP",
    mean=None,
    std=None
):
    """
    Menyimpan hasil visual test image:
    original, ground truth, prediction, probability map, overlay, comparison.

    Catatan:
    - Model diasumsikan output logits.
    - Karena training memakai BCEWithLogitsLoss, prediksi harus melewati sigmoid.
    """

    model.eval()

    pred_dir = os.path.join(output_dir, "pred_masks")
    gt_dir = os.path.join(output_dir, "gt_masks")
    prob_dir = os.path.join(output_dir, "prob_maps")
    overlay_dir = os.path.join(output_dir, "overlays")
    comparison_dir = os.path.join(output_dir, "comparison")

    for d in [pred_dir, gt_dir, prob_dir, overlay_dir, comparison_dir]:
        os.makedirs(d, exist_ok=True)

    saved_count = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            imgs, masks, paths = _unpack_batch(batch)

            imgs = imgs.to(device)
            masks = masks.to(device).float()

            logits = model(imgs)
            masks = normalize_mask_shape(masks, logits)

            probs = torch.sigmoid(logits)
            preds = (probs >= threshold).float()

            batch_size = imgs.size(0)

            for i in range(batch_size):
                if max_save is not None and saved_count >= max_save:
                    print(f"\nSaved {saved_count} test image results to: {output_dir}")
                    return

                img_np = tensor_to_numpy_image(
                    imgs[i],
                    mean=mean,
                    std=std
                )

                gt_np = tensor_to_numpy_mask(masks[i])
                prob_np = tensor_to_numpy_mask(probs[i])
                pred_np = tensor_to_numpy_mask(preds[i])

                if paths is not None:
                    if isinstance(paths, (list, tuple)):
                        base_name = os.path.splitext(os.path.basename(str(paths[i])))[0]
                    else:
                        base_name = f"batch_{batch_idx}_image_{i}"
                else:
                    base_name = f"batch_{batch_idx}_image_{i}"

                # Save GT mask
                gt_save = (gt_np * 255).astype(np.uint8)
                Image.fromarray(gt_save).save(
                    os.path.join(gt_dir, f"{base_name}_gt.png")
                )

                # Save prediction mask
                pred_save = (pred_np * 255).astype(np.uint8)
                Image.fromarray(pred_save).save(
                    os.path.join(pred_dir, f"{base_name}_pred.png")
                )

                # Save probability map
                prob_save = (prob_np * 255).astype(np.uint8)
                Image.fromarray(prob_save).save(
                    os.path.join(prob_dir, f"{base_name}_prob.png")
                )

                # Save overlay
                overlay_np = create_overlay_image(img_np, pred_np, alpha=0.45)
                overlay_save = (overlay_np * 255).astype(np.uint8)
                Image.fromarray(overlay_save).save(
                    os.path.join(overlay_dir, f"{base_name}_overlay.png")
                )

                # Save comparison figure
                plt.figure(figsize=(16, 4))

                plt.subplot(1, 5, 1)
                plt.imshow(img_np)
                plt.title("Original Image")
                plt.axis("off")

                plt.subplot(1, 5, 2)
                plt.imshow(gt_np, cmap="gray")
                plt.title("Ground Truth")
                plt.axis("off")

                plt.subplot(1, 5, 3)
                plt.imshow(prob_np, cmap="gray")
                plt.title("Probability Map")
                plt.axis("off")

                plt.subplot(1, 5, 4)
                plt.imshow(pred_np, cmap="gray")
                plt.title(f"Prediction\nThreshold={threshold}")
                plt.axis("off")

                plt.subplot(1, 5, 5)
                plt.imshow(overlay_np)
                plt.title("Prediction Overlay")
                plt.axis("off")

                plt.suptitle(f"{model_name} - {base_name}", fontsize=14)
                plt.tight_layout()

                comparison_path = os.path.join(
                    comparison_dir,
                    f"{base_name}_comparison.png"
                )

                plt.savefig(comparison_path, dpi=300, bbox_inches="tight")
                plt.close()

                saved_count += 1

    print(f"\nSaved {saved_count} test image results to: {output_dir}")
    
def calculate_flops_pytorch(model, input_size=(3, 224, 224), device="cuda"):
    model.eval()
    model.to(device)

    dummy_input = torch.randn(1, *input_size).to(device)

    macs, params = profile(
        model,
        inputs=(dummy_input,),
        verbose=False
    )

    flops = 2 * macs

    macs_fmt, flops_fmt, params_fmt = clever_format(
        [macs, flops, params],
        "%.4f"
    )

    print("\n================ MODEL COMPLEXITY ================")
    print(f"Input size : {dummy_input.shape}")
    print(f"MACs       : {macs_fmt}")
    print(f"FLOPs      : {flops_fmt}")
    print(f"Params     : {params_fmt}")
    print("==================================================")

    return {
        "macs": macs,
        "flops": flops,
        "params": params,
        "macs_readable": macs_fmt,
        "flops_readable": flops_fmt,
        "params_readable": params_fmt
    }

    
# ============================================================
# FINAL TEST EVALUATION USING BEST MODEL
# ============================================================
save_dir = "comparative_model_2_results"
THRESHOLD=0.5
best_model = DAML_SMP(classes=1).to(device)
best_model.load_state_dict(torch.load(best_model_path, map_location=device))
best_model.eval()

final_summary_csv = os.path.join(
    save_dir,
    "Comparative_model_2_final_test_metrics.csv"
)

final_result, final_per_image_df = evaluate_segmentation_model_pytorch(
    model=best_model,
    data_loader=test_loader,
    criterion=criterion,
    device=device,
    threshold=THRESHOLD,
    save_csv_path=final_summary_csv,
    model_name="DAML_SMP"
)

# ============================================================
# SAVE FINAL TEST IMAGE RESULTS
# ============================================================

test_image_output_dir = os.path.join(
    save_dir,
    "test_images"
)

save_test_image_results_pytorch(
    model=best_model,
    data_loader=test_loader,
    device=device,
    output_dir=test_image_output_dir,
    threshold=THRESHOLD,
    max_save=None,
    model_name="DAML_SMP",
    mean=None,
    std=None
)

complexity = calculate_flops_pytorch(
    model=best_model,
    input_size=(3, 224, 224),
    device=device
)

flops_csv = os.path.join(save_dir, "Comparative_model_2_flops_params.csv")

pd.DataFrame([{
    "model": "DAML_SMP",
    "input_size": "3x224x224",
    "macs": complexity["macs"],
    "flops": complexity["flops"],
    "params": complexity["params"],
    "macs_readable": complexity["macs_readable"],
    "flops_readable": complexity["flops_readable"],
    "params_readable": complexity["params_readable"]
}]).to_csv(flops_csv, index=False)

print(f"FLOPs and params saved to: {flops_csv}")

print("\n================ FINAL TEST SUMMARY ================")
print(final_result)
print(f"\nTest image results saved at: {test_image_output_dir}")

#%% Model 3 (Unified wound) https://doi.org/10.1016/j.mlwa.2024.100616
import os
import time
import pandas as pd
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ============================================================
# DENSENET-ASPP ATTENTION U-NET / DAML_SMP CORRECTED VERSION
# ============================================================

class SqueezeAndExcite(nn.Module):
    def __init__(self, channel, reduction=16):
        super().__init__()
        hidden = max(channel // reduction, 1)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channel, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


class ASPPBlock(nn.Module):
    """
    ASPP corrected:
    - Tidak memakai Upsample fixed 192//16.
    - Pooling branch di-resize dinamis mengikuti ukuran feature map input.
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.avg_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=6, dilation=6, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=12, dilation=12, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.conv4 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=18, dilation=18, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.1)
        )

    def forward(self, x):
        size = x.shape[-2:]

        p = self.avg_pool(x)
        p = F.interpolate(p, size=size, mode="bilinear", align_corners=False)

        x1 = self.conv1(x)
        x2 = self.conv2(x)
        x3 = self.conv3(x)
        x4 = self.conv4(x)

        res = torch.cat([p, x1, x2, x3, x4], dim=1)
        return self.project(res)


class AttentionGate(nn.Module):
    def __init__(self, F_g, F_l, F_int):
        super().__init__()

        self.W_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )

        self.W_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(F_int)
        )

        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, stride=1, padding=0, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        g1 = self.W_g(g)
        x1 = self.W_x(x)

        # Safety jika ukuran spatial tidak sama karena input bukan kelipatan 32
        if g1.shape[-2:] != x1.shape[-2:]:
            g1 = F.interpolate(
                g1,
                size=x1.shape[-2:],
                mode="bilinear",
                align_corners=False
            )

        psi = self.relu(g1 + x1)
        psi = self.psi(psi)

        return x * psi


class ConvolutionalBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.2):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            SqueezeAndExcite(out_ch)
        )

    def forward(self, x):
        return self.conv(x)


def load_densenet121_features(pretrained=True):
    """
    Kompatibel untuk torchvision lama dan baru.
    """
    try:
        if pretrained:
            weights = models.DenseNet121_Weights.IMAGENET1K_V1
        else:
            weights = None
        densenet = models.densenet121(weights=weights)
    except Exception:
        densenet = models.densenet121(pretrained=pretrained)

    return densenet.features


class DAML_SMP(nn.Module):
    """
    Corrected:
    - Output berupa raw logits.
    - Tidak memakai torch.sigmoid() di forward.
    - Cocok dengan nn.BCEWithLogitsLoss().
    - Final output mengikuti ukuran input asli, bukan fixed 192x192.
    """
    def __init__(self, classes=1, pretrained=True):
        super().__init__()

        feats = load_densenet121_features(pretrained=pretrained)

        self.enc1 = nn.Sequential(feats.conv0, feats.norm0, feats.relu0)       # 64
        self.enc2 = nn.Sequential(feats.pool0, feats.denseblock1)              # 256
        self.enc3 = nn.Sequential(feats.transition1, feats.denseblock2)         # 512
        self.enc4 = nn.Sequential(feats.transition2, feats.denseblock3)         # 1024
        self.bottleneck = nn.Sequential(feats.transition3, feats.denseblock4, feats.norm5)  # 1024

        self.aspp = ASPPBlock(1024, 512)

        self.up4 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.att4 = AttentionGate(F_g=256, F_l=1024, F_int=256)
        self.conv4 = ConvolutionalBlock(256 + 1024, 256)

        self.up3 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.att3 = AttentionGate(F_g=128, F_l=512, F_int=128)
        self.conv3 = ConvolutionalBlock(128 + 512, 128)

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.att2 = AttentionGate(F_g=64, F_l=256, F_int=64)
        self.conv2 = ConvolutionalBlock(64 + 256, 64)

        self.up1 = nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2)
        self.att1 = AttentionGate(F_g=64, F_l=64, F_int=32)
        self.conv1 = ConvolutionalBlock(64 + 64, 64)

        self.final_conv = nn.Conv2d(64, classes, kernel_size=1)

    @staticmethod
    def _resize_like(src, ref):
        if src.shape[-2:] != ref.shape[-2:]:
            src = F.interpolate(
                src,
                size=ref.shape[-2:],
                mode="bilinear",
                align_corners=False
            )
        return src

    def forward(self, x):
        input_size = x.shape[-2:]

        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)

        bn = self.bottleneck(e4)
        b = self.aspp(bn)

        d4 = self.up4(b)
        d4 = self._resize_like(d4, e4)
        s4 = self.att4(g=d4, x=e4)
        d4 = torch.cat([d4, s4], dim=1)
        d4 = self.conv4(d4)

        d3 = self.up3(d4)
        d3 = self._resize_like(d3, e3)
        s3 = self.att3(g=d3, x=e3)
        d3 = torch.cat([d3, s3], dim=1)
        d3 = self.conv3(d3)

        d2 = self.up2(d3)
        d2 = self._resize_like(d2, e2)
        s2 = self.att2(g=d2, x=e2)
        d2 = torch.cat([d2, s2], dim=1)
        d2 = self.conv2(d2)

        d1 = self.up1(d2)
        d1 = self._resize_like(d1, e1)
        s1 = self.att1(g=d1, x=e1)
        d1 = torch.cat([d1, s1], dim=1)
        d1 = self.conv1(d1)

        out = F.interpolate(
            d1,
            size=input_size,
            mode="bilinear",
            align_corners=False
        )

        logits = self.final_conv(out)
        return logits


# ============================================================
# METRICS AND UTILITIES
# ============================================================

def _unpack_batch(batch):
    if isinstance(batch, (list, tuple)):
        if len(batch) == 2:
            imgs, masks = batch
            paths = None
        elif len(batch) >= 3:
            imgs, masks, paths = batch[0], batch[1], batch[2]
        else:
            raise ValueError("Format batch tidak valid.")
    else:
        raise ValueError("Batch harus berupa tuple/list: (imgs, masks) atau (imgs, masks, paths).")

    return imgs, masks, paths


def prepare_masks_for_bce(masks, preds):
    """
    Membuat mask aman untuk BCEWithLogitsLoss:
    - shape menjadi [B, 1, H, W]
    - dtype float
    - resize nearest jika ukuran tidak sama
    - skala 0/255 otomatis menjadi 0/1
    - threshold menjadi binary
    """
    if masks.ndim == 3:
        masks = masks.unsqueeze(1)

    masks = masks.float()

    # Jika mask masih 0-255, ubah ke 0-1
    if masks.max() > 1.0:
        masks = masks / 255.0

    if masks.shape[-2:] != preds.shape[-2:]:
        masks = F.interpolate(
            masks,
            size=preds.shape[-2:],
            mode="nearest"
        )

    masks = (masks >= 0.5).float()
    return masks


def calculate_binary_confusion(pred_bin, true_bin):
    pred_bin = pred_bin.bool()
    true_bin = true_bin.bool()

    tp = torch.logical_and(pred_bin, true_bin).sum().item()
    fp = torch.logical_and(pred_bin, torch.logical_not(true_bin)).sum().item()
    fn = torch.logical_and(torch.logical_not(pred_bin), true_bin).sum().item()
    tn = torch.logical_and(torch.logical_not(pred_bin), torch.logical_not(true_bin)).sum().item()

    return tp, fp, fn, tn


def metrics_from_confusion(tp, fp, fn, tn, eps=1e-7):
    return {
        "dice": (2 * tp + eps) / (2 * tp + fp + fn + eps),
        "iou": (tp + eps) / (tp + fp + fn + eps),
        "precision": (tp + eps) / (tp + fp + eps),
        "recall": (tp + eps) / (tp + fn + eps),
        "specificity": (tn + eps) / (tn + fp + eps),
        "accuracy": (tp + tn + eps) / (tp + tn + fp + fn + eps)
    }


def evaluate_segmentation_model_pytorch(
    model,
    data_loader,
    criterion=None,
    device="cuda",
    threshold=0.5,
    save_csv_path=None,
    model_name="DAML_SMP",
    verbose=True
):
    model.eval()

    total_loss = 0.0
    total_batches = 0

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    total_images = 0
    total_inference_time = 0.0

    prob_means = []
    pred_positive_ratios = []
    gt_positive_ratios = []

    per_image_rows = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            imgs, masks, paths = _unpack_batch(batch)

            imgs = imgs.to(device)
            masks = masks.to(device).float()

            if str(device).startswith("cuda"):
                torch.cuda.synchronize()

            start_time = time.time()
            logits = model(imgs)

            if str(device).startswith("cuda"):
                torch.cuda.synchronize()

            end_time = time.time()
            total_inference_time += (end_time - start_time)

            masks = prepare_masks_for_bce(masks, logits)

            if criterion is not None:
                loss = criterion(logits, masks)
                total_loss += loss.item()
                total_batches += 1

            probs = torch.sigmoid(logits)
            pred_bin = (probs >= threshold).float()
            true_bin = masks

            prob_means.append(probs.mean().item())
            pred_positive_ratios.append(pred_bin.mean().item())
            gt_positive_ratios.append(true_bin.mean().item())

            tp, fp, fn, tn = calculate_binary_confusion(pred_bin, true_bin)

            total_tp += tp
            total_fp += fp
            total_fn += fn
            total_tn += tn

            batch_size = imgs.size(0)
            total_images += batch_size

            for i in range(batch_size):
                img_pred = pred_bin[i:i + 1]
                img_true = true_bin[i:i + 1]

                img_tp, img_fp, img_fn, img_tn = calculate_binary_confusion(img_pred, img_true)
                img_metrics = metrics_from_confusion(img_tp, img_fp, img_fn, img_tn)

                if paths is not None and isinstance(paths, (list, tuple)):
                    image_name = os.path.basename(str(paths[i]))
                else:
                    image_name = f"batch_{batch_idx}_image_{i}"

                per_image_rows.append({
                    "model": model_name,
                    "image": image_name,
                    "threshold": threshold,
                    **img_metrics
                })

    dataset_metrics = metrics_from_confusion(total_tp, total_fp, total_fn, total_tn)
    avg_loss = total_loss / max(total_batches, 1) if criterion is not None else None
    avg_inference_time = total_inference_time / max(total_images, 1)

    result = {
        "model": model_name,
        "threshold": threshold,
        "loss": avg_loss,
        **dataset_metrics,
        "avg_inference_time_sec_per_image": avg_inference_time,
        "num_images": total_images,
        "prob_mean": float(np.mean(prob_means)) if prob_means else 0.0,
        "pred_positive_ratio": float(np.mean(pred_positive_ratios)) if pred_positive_ratios else 0.0,
        "gt_positive_ratio": float(np.mean(gt_positive_ratios)) if gt_positive_ratios else 0.0
    }

    df_per_image = pd.DataFrame(per_image_rows)

    if save_csv_path is not None:
        save_dirname = os.path.dirname(save_csv_path)
        if save_dirname:
            os.makedirs(save_dirname, exist_ok=True)

        summary_csv = save_csv_path
        per_image_csv = save_csv_path.replace(".csv", "_per_image.csv")

        pd.DataFrame([result]).to_csv(summary_csv, index=False)
        df_per_image.to_csv(per_image_csv, index=False)

    if verbose:
        print("\n================ EVALUATION RESULT ================")
        print(f"Model        : {model_name}")
        print(f"Threshold    : {threshold:.2f}")

        if avg_loss is not None:
            print(f"Loss         : {avg_loss:.4f}")

        print(f"Dice         : {result['dice']:.4f}")
        print(f"IoU          : {result['iou']:.4f}")
        print(f"Precision    : {result['precision']:.4f}")
        print(f"Recall       : {result['recall']:.4f}")
        print(f"Specificity  : {result['specificity']:.4f}")
        print(f"Accuracy     : {result['accuracy']:.4f}")
        print(f"Inference    : {result['avg_inference_time_sec_per_image']:.6f} sec/image")
        print(f"Prob mean    : {result['prob_mean']:.4f}")
        print(f"Pred+ ratio  : {result['pred_positive_ratio']:.4f}")
        print(f"GT+ ratio    : {result['gt_positive_ratio']:.4f}")
        print(f"Total Images : {result['num_images']}")

        if save_csv_path is not None:
            print(f"\nSummary metrics saved to   : {summary_csv}")
            print(f"Per-image metrics saved to : {per_image_csv}")

    return result, df_per_image


# ============================================================
# TRAINING SCRIPT
# ============================================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DAML_SMP(classes=1, pretrained=True).to(device)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=1e-5
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=10
)

EPOCHS = 150
THRESHOLD = 0.5

save_dir = "comparative_model_3_results"
os.makedirs(save_dir, exist_ok=True)

best_model_path = os.path.join(save_dir, "Comparative_model_3_dataset1_new_best.pth")
last_model_path = os.path.join(save_dir, "Comparative_model_3_dataset1_new_last.pth")

train_losses = []
val_losses = []
history_rows = []

best_dice = -1.0


for epoch in range(EPOCHS):
    start_time = time.time()

    # ========================================================
    # TRAINING
    # ========================================================
    model.train()
    running_loss = 0.0

    for batch in train_loader:
        imgs, masks, _ = _unpack_batch(batch)

        imgs = imgs.to(device)
        masks = masks.to(device).float()

        optimizer.zero_grad()

        logits = model(imgs)
        masks = prepare_masks_for_bce(masks, logits)

        loss = criterion(logits, masks)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    train_loss = running_loss / max(len(train_loader), 1)
    train_losses.append(train_loss)

    eval_loader = test_loader

    val_result, _ = evaluate_segmentation_model_pytorch(
        model=model,
        data_loader=eval_loader,
        criterion=criterion,
        device=device,
        threshold=THRESHOLD,
        save_csv_path=None,
        model_name="DAML_SMP_validation",
        verbose=False
    )

    val_loss = val_result["loss"]
    val_losses.append(val_loss)

    scheduler.step()

    epoch_duration = time.time() - start_time
    current_dice = val_result["dice"]

    if current_dice > best_dice:
        best_dice = current_dice
        torch.save(model.state_dict(), best_model_path)
        best_status = "Best model updated"
    else:
        best_status = ""

    history_rows.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "dice": val_result["dice"],
        "iou": val_result["iou"],
        "precision": val_result["precision"],
        "recall": val_result["recall"],
        "specificity": val_result["specificity"],
        "accuracy": val_result["accuracy"],
        "prob_mean": val_result["prob_mean"],
        "pred_positive_ratio": val_result["pred_positive_ratio"],
        "gt_positive_ratio": val_result["gt_positive_ratio"],
        "avg_inference_time_sec_per_image": val_result["avg_inference_time_sec_per_image"],
        "epoch_time_sec": epoch_duration,
        "lr": optimizer.param_groups[0]["lr"]
    })

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Dice: {val_result['dice']:.4f} | "
        f"IoU: {val_result['iou']:.4f} | "
        f"Precision: {val_result['precision']:.4f} | "
        f"Recall: {val_result['recall']:.4f} | "
        f"Specificity: {val_result['specificity']:.4f} | "
        f"Acc: {val_result['accuracy']:.4f} | "
        f"Pred+: {val_result['pred_positive_ratio']:.4f} | "
        f"GT+: {val_result['gt_positive_ratio']:.4f} | "
        f"Time: {epoch_duration:.2f}s | "
        f"{best_status}"
    )


# Save last model
torch.save(model.state_dict(), last_model_path)

# Save training history
history_df = pd.DataFrame(history_rows)
history_csv = os.path.join(save_dir, "Comparative_model_3_training_history.csv")
history_df.to_csv(history_csv, index=False)

print("\nTraining completed.")
print(f"Best model saved at : {best_model_path}")
print(f"Last model saved at : {last_model_path}")
print(f"History saved at    : {history_csv}")


# ============================================================
# FINAL TEST EVALUATION USING BEST MODEL
# ============================================================

best_model = DAML_SMP(classes=1, pretrained=False).to(device)
best_model.load_state_dict(torch.load(best_model_path, map_location=device))
best_model.eval()

final_summary_csv = os.path.join(
    save_dir,
    "Comparative_model_3_final_test_metrics.csv"
)

final_result, final_per_image_df = evaluate_segmentation_model_pytorch(
    model=best_model,
    data_loader=test_loader,
    criterion=criterion,
    device=device,
    threshold=THRESHOLD,
    save_csv_path=final_summary_csv,
    model_name="DAML_SMP_DenseNet_ASPP",
    verbose=True
)

print("\n================ FINAL TEST SUMMARY ================")
print(final_result)

#%%
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
from thop import profile, clever_format

# ============================================================
# SAVE TEST IMAGE RESULTS FOR PYTORCH SEGMENTATION
# ============================================================

def tensor_to_numpy_image(img_tensor, mean=None, std=None):
    """
    Convert tensor image [C,H,W] ke numpy image [H,W,C].
    Jika memakai ImageNet normalization, isi mean dan std.
    """
    img = img_tensor.detach().cpu().float()

    if img.ndim == 4:
        img = img[0]

    # [C,H,W] -> [H,W,C]
    img = img.permute(1, 2, 0).numpy()

    if mean is not None and std is not None:
        mean = np.array(mean).reshape(1, 1, 3)
        std = np.array(std).reshape(1, 1, 3)
        img = img * std + mean

    img = np.clip(img, 0, 1)
    return img


def tensor_to_numpy_mask(mask_tensor):
    """
    Convert mask tensor [1,H,W] atau [H,W] ke numpy [H,W].
    """
    mask = mask_tensor.detach().cpu().float()

    if mask.ndim == 4:
        mask = mask[0]

    if mask.ndim == 3:
        mask = mask.squeeze(0)

    mask = mask.numpy()
    mask = np.clip(mask, 0, 1)
    return mask


def create_overlay_image(image_np, mask_np, alpha=0.45):
    """
    Overlay mask merah di atas original image.
    image_np: [H,W,3], range 0-1
    mask_np : [H,W], range 0/1
    """
    image_np = np.clip(image_np, 0, 1)

    overlay = image_np.copy()
    red_mask = np.zeros_like(image_np)
    red_mask[..., 0] = 1.0

    mask_bool = mask_np > 0.5
    overlay[mask_bool] = (
        (1 - alpha) * image_np[mask_bool] +
        alpha * red_mask[mask_bool]
    )

    overlay = np.clip(overlay, 0, 1)
    return overlay

def normalize_mask_shape(masks, preds):
    """
    Pastikan shape mask sama dengan prediksi.
    Umumnya:
    preds: [B, 1, H, W]
    masks: [B, H, W] atau [B, 1, H, W]
    """
    if masks.ndim == 3:
        masks = masks.unsqueeze(1)

    masks = masks.float()

    if masks.shape[-2:] != preds.shape[-2:]:
        masks = torch.nn.functional.interpolate(
            masks,
            size=preds.shape[-2:],
            mode="nearest"
        )

    return masks

def save_test_image_results_pytorch(
    model,
    data_loader,
    device,
    output_dir,
    threshold=0.5,
    max_save=None,
    model_name="DAML_SMP",
    mean=None,
    std=None
):
    """
    Menyimpan hasil visual test image:
    original, ground truth, prediction, probability map, overlay, comparison.

    Catatan:
    - Model diasumsikan output logits.
    - Karena training memakai BCEWithLogitsLoss, prediksi harus melewati sigmoid.
    """

    model.eval()

    pred_dir = os.path.join(output_dir, "pred_masks")
    gt_dir = os.path.join(output_dir, "gt_masks")
    prob_dir = os.path.join(output_dir, "prob_maps")
    overlay_dir = os.path.join(output_dir, "overlays")
    comparison_dir = os.path.join(output_dir, "comparison")

    for d in [pred_dir, gt_dir, prob_dir, overlay_dir, comparison_dir]:
        os.makedirs(d, exist_ok=True)

    saved_count = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            imgs, masks, paths = _unpack_batch(batch)

            imgs = imgs.to(device)
            masks = masks.to(device).float()

            logits = model(imgs)
            masks = normalize_mask_shape(masks, logits)

            probs = torch.sigmoid(logits)
            preds = (probs >= threshold).float()

            batch_size = imgs.size(0)

            for i in range(batch_size):
                if max_save is not None and saved_count >= max_save:
                    print(f"\nSaved {saved_count} test image results to: {output_dir}")
                    return

                img_np = tensor_to_numpy_image(
                    imgs[i],
                    mean=mean,
                    std=std
                )

                gt_np = tensor_to_numpy_mask(masks[i])
                prob_np = tensor_to_numpy_mask(probs[i])
                pred_np = tensor_to_numpy_mask(preds[i])

                if paths is not None:
                    if isinstance(paths, (list, tuple)):
                        base_name = os.path.splitext(os.path.basename(str(paths[i])))[0]
                    else:
                        base_name = f"batch_{batch_idx}_image_{i}"
                else:
                    base_name = f"batch_{batch_idx}_image_{i}"

                # Save GT mask
                gt_save = (gt_np * 255).astype(np.uint8)
                Image.fromarray(gt_save).save(
                    os.path.join(gt_dir, f"{base_name}_gt.png")
                )

                # Save prediction mask
                pred_save = (pred_np * 255).astype(np.uint8)
                Image.fromarray(pred_save).save(
                    os.path.join(pred_dir, f"{base_name}_pred.png")
                )

                # Save probability map
                prob_save = (prob_np * 255).astype(np.uint8)
                Image.fromarray(prob_save).save(
                    os.path.join(prob_dir, f"{base_name}_prob.png")
                )

                # Save overlay
                overlay_np = create_overlay_image(img_np, pred_np, alpha=0.45)
                overlay_save = (overlay_np * 255).astype(np.uint8)
                Image.fromarray(overlay_save).save(
                    os.path.join(overlay_dir, f"{base_name}_overlay.png")
                )

                # Save comparison figure
                plt.figure(figsize=(16, 4))

                plt.subplot(1, 5, 1)
                plt.imshow(img_np)
                plt.title("Original Image")
                plt.axis("off")

                plt.subplot(1, 5, 2)
                plt.imshow(gt_np, cmap="gray")
                plt.title("Ground Truth")
                plt.axis("off")

                plt.subplot(1, 5, 3)
                plt.imshow(prob_np, cmap="gray")
                plt.title("Probability Map")
                plt.axis("off")

                plt.subplot(1, 5, 4)
                plt.imshow(pred_np, cmap="gray")
                plt.title(f"Prediction\nThreshold={threshold}")
                plt.axis("off")

                plt.subplot(1, 5, 5)
                plt.imshow(overlay_np)
                plt.title("Prediction Overlay")
                plt.axis("off")

                plt.suptitle(f"{model_name} - {base_name}", fontsize=14)
                plt.tight_layout()

                comparison_path = os.path.join(
                    comparison_dir,
                    f"{base_name}_comparison.png"
                )

                plt.savefig(comparison_path, dpi=300, bbox_inches="tight")
                plt.close()

                saved_count += 1

    print(f"\nSaved {saved_count} test image results to: {output_dir}")
    
def calculate_flops_pytorch(model, input_size=(3, 224, 224), device="cuda"):
    model.eval()
    model.to(device)

    dummy_input = torch.randn(1, *input_size).to(device)

    macs, params = profile(
        model,
        inputs=(dummy_input,),
        verbose=False
    )

    flops = 2 * macs

    macs_fmt, flops_fmt, params_fmt = clever_format(
        [macs, flops, params],
        "%.4f"
    )

    print("\n================ MODEL COMPLEXITY ================")
    print(f"Input size : {dummy_input.shape}")
    print(f"MACs       : {macs_fmt}")
    print(f"FLOPs      : {flops_fmt}")
    print(f"Params     : {params_fmt}")
    print("==================================================")

    return {
        "macs": macs,
        "flops": flops,
        "params": params,
        "macs_readable": macs_fmt,
        "flops_readable": flops_fmt,
        "params_readable": params_fmt
    }

    
# ============================================================
# FINAL TEST EVALUATION USING BEST MODEL
# ============================================================
save_dir = "comparative_model_3_results"
THRESHOLD=0.5

best_model = DAML_SMP(classes=1).to(device)
best_model.load_state_dict(torch.load(best_model_path, map_location=device))
best_model.eval()

final_summary_csv = os.path.join(
    save_dir,
    "Comparative_model_3_final_test_metrics.csv"
)

final_result, final_per_image_df = evaluate_segmentation_model_pytorch(
    model=best_model,
    data_loader=test_loader,
    criterion=criterion,
    device=device,
    threshold=THRESHOLD,
    save_csv_path=final_summary_csv,
    model_name="DAML_SMP"
)

# ============================================================
# SAVE FINAL TEST IMAGE RESULTS
# ============================================================

test_image_output_dir = os.path.join(
    save_dir,
    "test_images"
)

save_test_image_results_pytorch(
    model=best_model,
    data_loader=test_loader,
    device=device,
    output_dir=test_image_output_dir,
    threshold=THRESHOLD,
    max_save=None,
    model_name="DAML_SMP",
    mean=None,
    std=None
)

complexity = calculate_flops_pytorch(
    model=best_model,
    input_size=(3, 224, 224),
    device=device
)

flops_csv = os.path.join(save_dir, "Comparative_model_3_flops_params.csv")

pd.DataFrame([{
    "model": "DAML_SMP",
    "input_size": "3x224x224",
    "macs": complexity["macs"],
    "flops": complexity["flops"],
    "params": complexity["params"],
    "macs_readable": complexity["macs_readable"],
    "flops_readable": complexity["flops_readable"],
    "params_readable": complexity["params_readable"]
}]).to_csv(flops_csv, index=False)

print(f"FLOPs and params saved to: {flops_csv}")

print("\n================ FINAL TEST SUMMARY ================")
print(final_result)
print(f"\nTest image results saved at: {test_image_output_dir}")
#%%Model 4 (FUSeg) https://doi.org/10.3390/info15030140
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp
import os
import time
import pandas as pd
import numpy as np

class DAML_SMP(nn.Module):
    def __init__(self, classes=1):
        super(DAML_SMP, self).__init__()
        
        # PERBAIKAN: Gunakan 'Linknet' bukan 'LinkNet'
        self.model1 = smp.Linknet(
            encoder_name="efficientnet-b1",
            encoder_weights="imagenet",
            in_channels=3,
            classes=classes
        )
        
        # Jalur Model 2: Unet (Sudah benar di kode sebelumnya)
        self.model2 = smp.Unet(
            encoder_name="efficientnet-b2",
            encoder_weights="imagenet",
            in_channels=3,
            classes=classes
        )

    def forward(self, x):
        # Sesuai diagram: Kedua model menerima input yang sama
        # Input size diharapkan (batch, 3, 192, 192)
        
        out1 = self.model1(x)
        out2 = self.model2(x)
        
        # Ensemble Average: Merata-ratakan logit dari kedua model
        # Jika ini untuk segmentasi biner, kita rata-ratakan sebelum Sigmoid
        out_avg = (out1 + out2) / 2
        
        return out_avg

# Contoh Inisialisasi
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = DAML_SMP(classes=1).to(device)

# ============================================================
# SEGMENTATION METRICS FOR PYTORCH BINARY SEGMENTATION
# ============================================================

def _unpack_batch(batch):
    """
    Mendukung DataLoader dengan format:
    1. (imgs, masks)
    2. (imgs, masks, paths)
    """
    if isinstance(batch, (list, tuple)):
        if len(batch) == 2:
            imgs, masks = batch
            paths = None
        elif len(batch) >= 3:
            imgs, masks, paths = batch[0], batch[1], batch[2]
        else:
            raise ValueError("Format batch tidak valid.")
    else:
        raise ValueError("Batch harus berupa tuple/list: (imgs, masks) atau (imgs, masks, paths).")

    return imgs, masks, paths


def normalize_mask_shape(masks, preds):
    """
    Pastikan shape mask sama dengan prediksi.
    Umumnya:
    preds: [B, 1, H, W]
    masks: [B, H, W] atau [B, 1, H, W]
    """
    if masks.ndim == 3:
        masks = masks.unsqueeze(1)

    masks = masks.float()

    if masks.shape[-2:] != preds.shape[-2:]:
        masks = torch.nn.functional.interpolate(
            masks,
            size=preds.shape[-2:],
            mode="nearest"
        )

    return masks


def calculate_binary_confusion(pred_bin, true_bin):
    """
    pred_bin dan true_bin harus bernilai 0/1.
    """
    pred_bin = pred_bin.bool()
    true_bin = true_bin.bool()

    tp = torch.logical_and(pred_bin, true_bin).sum().item()
    fp = torch.logical_and(pred_bin, torch.logical_not(true_bin)).sum().item()
    fn = torch.logical_and(torch.logical_not(pred_bin), true_bin).sum().item()
    tn = torch.logical_and(torch.logical_not(pred_bin), torch.logical_not(true_bin)).sum().item()

    return tp, fp, fn, tn


def metrics_from_confusion(tp, fp, fn, tn, eps=1e-7):
    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    specificity = (tn + eps) / (tn + fp + eps)
    accuracy = (tp + tn + eps) / (tp + tn + fp + fn + eps)

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "accuracy": accuracy
    }


def evaluate_segmentation_model_pytorch(
    model,
    data_loader,
    criterion=None,
    device="cuda",
    threshold=0.5,
    save_csv_path=None,
    model_name="DAML_SMP"
):
    """
    Evaluasi model segmentasi binary PyTorch.

    Output model diasumsikan berupa logits karena training memakai BCEWithLogitsLoss.
    """
    model.eval()

    total_loss = 0.0
    total_batches = 0

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    total_images = 0
    total_inference_time = 0.0

    per_image_rows = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            imgs, masks, paths = _unpack_batch(batch)

            imgs = imgs.to(device)
            masks = masks.to(device).float()

            start_time = time.time()
            logits = model(imgs)
            torch.cuda.synchronize() if device == "cuda" else None
            end_time = time.time()

            inference_time = end_time - start_time
            total_inference_time += inference_time

            masks = normalize_mask_shape(masks, logits)

            if criterion is not None:
                loss = criterion(logits, masks)
                total_loss += loss.item()
                total_batches += 1

            probs = torch.sigmoid(logits)
            pred_bin = (probs >= threshold).float()
            true_bin = (masks >= 0.5).float()

            tp, fp, fn, tn = calculate_binary_confusion(pred_bin, true_bin)

            total_tp += tp
            total_fp += fp
            total_fn += fn
            total_tn += tn

            batch_size = imgs.size(0)
            total_images += batch_size

            # Per-image metrics
            for i in range(batch_size):
                img_pred = pred_bin[i:i+1]
                img_true = true_bin[i:i+1]

                img_tp, img_fp, img_fn, img_tn = calculate_binary_confusion(img_pred, img_true)
                img_metrics = metrics_from_confusion(img_tp, img_fp, img_fn, img_tn)

                if paths is not None:
                    if isinstance(paths, (list, tuple)):
                        image_name = os.path.basename(str(paths[i]))
                    else:
                        image_name = str(paths)
                else:
                    image_name = f"batch_{batch_idx}_image_{i}"

                per_image_rows.append({
                    "model": model_name,
                    "image": image_name,
                    "threshold": threshold,
                    **img_metrics
                })

    dataset_metrics = metrics_from_confusion(total_tp, total_fp, total_fn, total_tn)

    avg_loss = total_loss / max(total_batches, 1) if criterion is not None else None
    avg_inference_time = total_inference_time / max(total_images, 1)

    result = {
        "model": model_name,
        "threshold": threshold,
        "loss": avg_loss,
        **dataset_metrics,
        "avg_inference_time_sec_per_image": avg_inference_time,
        "num_images": total_images
    }

    print("\n================ EVALUATION RESULT ================")
    print(f"Model        : {model_name}")
    print(f"Threshold    : {threshold:.2f}")

    if avg_loss is not None:
        print(f"Loss         : {avg_loss:.4f}")

    print(f"Dice         : {result['dice']:.4f}")
    print(f"IoU          : {result['iou']:.4f}")
    print(f"Precision    : {result['precision']:.4f}")
    print(f"Recall       : {result['recall']:.4f}")
    print(f"Specificity  : {result['specificity']:.4f}")
    print(f"Accuracy     : {result['accuracy']:.4f}")
    print(f"Inference    : {result['avg_inference_time_sec_per_image']:.6f} sec/image")
    print(f"Total Images : {result['num_images']}")

    df_per_image = pd.DataFrame(per_image_rows)

    if save_csv_path is not None:
        os.makedirs(os.path.dirname(save_csv_path), exist_ok=True)

        summary_csv = save_csv_path
        per_image_csv = save_csv_path.replace(".csv", "_per_image.csv")

        pd.DataFrame([result]).to_csv(summary_csv, index=False)
        df_per_image.to_csv(per_image_csv, index=False)

        print(f"\nSummary metrics saved to   : {summary_csv}")
        print(f"Per-image metrics saved to : {per_image_csv}")

    return result, df_per_image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = DAML_SMP(classes=1).to(device)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=1e-4,
    weight_decay=1e-5
)

scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=10
)

EPOCHS = 150
THRESHOLD = 0.5

save_dir = "comparative_model_4_results"
os.makedirs(save_dir, exist_ok=True)

best_model_path = os.path.join(save_dir, "Comparative_model_4_dataset1_new_best.pth")
last_model_path = os.path.join(save_dir, "Comparative_model_4_dataset1_new_last.pth")

train_losses = []
val_losses = []
history_rows = []

best_dice = -1.0


for epoch in range(EPOCHS):
    start_time = time.time()

    # ========================================================
    # TRAINING
    # ========================================================
    model.train()
    running_loss = 0.0

    for batch in train_loader:
        imgs, masks, _ = _unpack_batch(batch)

        imgs = imgs.to(device)
        masks = masks.to(device).float()

        optimizer.zero_grad()

        logits = model(imgs)
        masks = normalize_mask_shape(masks, logits)

        loss = criterion(logits, masks)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)
    train_losses.append(train_loss)

    # ========================================================
    # VALIDATION WITH SAME METRICS
    # ========================================================
    val_result, _ = evaluate_segmentation_model_pytorch(
        model=model,
        data_loader=test_loader,
        criterion=criterion,
        device=device,
        threshold=THRESHOLD,
        save_csv_path=None,
        model_name="DAML_SMP_validation"
    )

    val_loss = val_result["loss"]
    val_losses.append(val_loss)

    scheduler.step()

    epoch_duration = time.time() - start_time

    current_dice = val_result["dice"]

    if current_dice > best_dice:
        best_dice = current_dice
        torch.save(model.state_dict(), best_model_path)
        best_status = "Best model updated"
    else:
        best_status = ""

    history_rows.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "dice": val_result["dice"],
        "iou": val_result["iou"],
        "precision": val_result["precision"],
        "recall": val_result["recall"],
        "specificity": val_result["specificity"],
        "accuracy": val_result["accuracy"],
        "avg_inference_time_sec_per_image": val_result["avg_inference_time_sec_per_image"],
        "epoch_time_sec": epoch_duration,
        "lr": optimizer.param_groups[0]["lr"]
    })

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Dice: {val_result['dice']:.4f} | "
        f"IoU: {val_result['iou']:.4f} | "
        f"Precision: {val_result['precision']:.4f} | "
        f"Recall: {val_result['recall']:.4f} | "
        f"Acc: {val_result['accuracy']:.4f} | "
        f"Time: {epoch_duration:.2f}s | "
        f"{best_status}"
    )


# Save last model
torch.save(model.state_dict(), last_model_path)

# Save training history
history_df = pd.DataFrame(history_rows)
history_csv = os.path.join(save_dir, "Comparative_model_4_training_history.csv")
history_df.to_csv(history_csv, index=False)

print("\nTraining completed.")
print(f"Best model saved at : {best_model_path}")
print(f"Last model saved at : {last_model_path}")
print(f"History saved at    : {history_csv}")

#%%
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
from thop import profile, clever_format

# ============================================================
# SAVE TEST IMAGE RESULTS FOR PYTORCH SEGMENTATION
# ============================================================

def tensor_to_numpy_image(img_tensor, mean=None, std=None):
    """
    Convert tensor image [C,H,W] ke numpy image [H,W,C].
    Jika memakai ImageNet normalization, isi mean dan std.
    """
    img = img_tensor.detach().cpu().float()

    if img.ndim == 4:
        img = img[0]

    # [C,H,W] -> [H,W,C]
    img = img.permute(1, 2, 0).numpy()

    if mean is not None and std is not None:
        mean = np.array(mean).reshape(1, 1, 3)
        std = np.array(std).reshape(1, 1, 3)
        img = img * std + mean

    img = np.clip(img, 0, 1)
    return img


def tensor_to_numpy_mask(mask_tensor):
    """
    Convert mask tensor [1,H,W] atau [H,W] ke numpy [H,W].
    """
    mask = mask_tensor.detach().cpu().float()

    if mask.ndim == 4:
        mask = mask[0]

    if mask.ndim == 3:
        mask = mask.squeeze(0)

    mask = mask.numpy()
    mask = np.clip(mask, 0, 1)
    return mask


def create_overlay_image(image_np, mask_np, alpha=0.45):
    """
    Overlay mask merah di atas original image.
    image_np: [H,W,3], range 0-1
    mask_np : [H,W], range 0/1
    """
    image_np = np.clip(image_np, 0, 1)

    overlay = image_np.copy()
    red_mask = np.zeros_like(image_np)
    red_mask[..., 0] = 1.0

    mask_bool = mask_np > 0.5
    overlay[mask_bool] = (
        (1 - alpha) * image_np[mask_bool] +
        alpha * red_mask[mask_bool]
    )

    overlay = np.clip(overlay, 0, 1)
    return overlay

def normalize_mask_shape(masks, preds):
    """
    Pastikan shape mask sama dengan prediksi.
    Umumnya:
    preds: [B, 1, H, W]
    masks: [B, H, W] atau [B, 1, H, W]
    """
    if masks.ndim == 3:
        masks = masks.unsqueeze(1)

    masks = masks.float()

    if masks.shape[-2:] != preds.shape[-2:]:
        masks = torch.nn.functional.interpolate(
            masks,
            size=preds.shape[-2:],
            mode="nearest"
        )

    return masks

def save_test_image_results_pytorch(
    model,
    data_loader,
    device,
    output_dir,
    threshold=0.5,
    max_save=None,
    model_name="DAML_SMP",
    mean=None,
    std=None
):
    """
    Menyimpan hasil visual test image:
    original, ground truth, prediction, probability map, overlay, comparison.

    Catatan:
    - Model diasumsikan output logits.
    - Karena training memakai BCEWithLogitsLoss, prediksi harus melewati sigmoid.
    """

    model.eval()

    pred_dir = os.path.join(output_dir, "pred_masks")
    gt_dir = os.path.join(output_dir, "gt_masks")
    prob_dir = os.path.join(output_dir, "prob_maps")
    overlay_dir = os.path.join(output_dir, "overlays")
    comparison_dir = os.path.join(output_dir, "comparison")

    for d in [pred_dir, gt_dir, prob_dir, overlay_dir, comparison_dir]:
        os.makedirs(d, exist_ok=True)

    saved_count = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            imgs, masks, paths = _unpack_batch(batch)

            imgs = imgs.to(device)
            masks = masks.to(device).float()

            logits = model(imgs)
            masks = normalize_mask_shape(masks, logits)

            probs = torch.sigmoid(logits)
            preds = (probs >= threshold).float()

            batch_size = imgs.size(0)

            for i in range(batch_size):
                if max_save is not None and saved_count >= max_save:
                    print(f"\nSaved {saved_count} test image results to: {output_dir}")
                    return

                img_np = tensor_to_numpy_image(
                    imgs[i],
                    mean=mean,
                    std=std
                )

                gt_np = tensor_to_numpy_mask(masks[i])
                prob_np = tensor_to_numpy_mask(probs[i])
                pred_np = tensor_to_numpy_mask(preds[i])

                if paths is not None:
                    if isinstance(paths, (list, tuple)):
                        base_name = os.path.splitext(os.path.basename(str(paths[i])))[0]
                    else:
                        base_name = f"batch_{batch_idx}_image_{i}"
                else:
                    base_name = f"batch_{batch_idx}_image_{i}"

                # Save GT mask
                gt_save = (gt_np * 255).astype(np.uint8)
                Image.fromarray(gt_save).save(
                    os.path.join(gt_dir, f"{base_name}_gt.png")
                )

                # Save prediction mask
                pred_save = (pred_np * 255).astype(np.uint8)
                Image.fromarray(pred_save).save(
                    os.path.join(pred_dir, f"{base_name}_pred.png")
                )

                # Save probability map
                prob_save = (prob_np * 255).astype(np.uint8)
                Image.fromarray(prob_save).save(
                    os.path.join(prob_dir, f"{base_name}_prob.png")
                )

                # Save overlay
                overlay_np = create_overlay_image(img_np, pred_np, alpha=0.45)
                overlay_save = (overlay_np * 255).astype(np.uint8)
                Image.fromarray(overlay_save).save(
                    os.path.join(overlay_dir, f"{base_name}_overlay.png")
                )

                # Save comparison figure
                plt.figure(figsize=(16, 4))

                plt.subplot(1, 5, 1)
                plt.imshow(img_np)
                plt.title("Original Image")
                plt.axis("off")

                plt.subplot(1, 5, 2)
                plt.imshow(gt_np, cmap="gray")
                plt.title("Ground Truth")
                plt.axis("off")

                plt.subplot(1, 5, 3)
                plt.imshow(prob_np, cmap="gray")
                plt.title("Probability Map")
                plt.axis("off")

                plt.subplot(1, 5, 4)
                plt.imshow(pred_np, cmap="gray")
                plt.title(f"Prediction\nThreshold={threshold}")
                plt.axis("off")

                plt.subplot(1, 5, 5)
                plt.imshow(overlay_np)
                plt.title("Prediction Overlay")
                plt.axis("off")

                plt.suptitle(f"{model_name} - {base_name}", fontsize=14)
                plt.tight_layout()

                comparison_path = os.path.join(
                    comparison_dir,
                    f"{base_name}_comparison.png"
                )

                plt.savefig(comparison_path, dpi=300, bbox_inches="tight")
                plt.close()

                saved_count += 1

    print(f"\nSaved {saved_count} test image results to: {output_dir}")
    
def calculate_flops_pytorch(model, input_size=(3, 224, 224), device="cuda"):
    model.eval()
    model.to(device)

    dummy_input = torch.randn(1, *input_size).to(device)

    macs, params = profile(
        model,
        inputs=(dummy_input,),
        verbose=False
    )

    flops = 2 * macs

    macs_fmt, flops_fmt, params_fmt = clever_format(
        [macs, flops, params],
        "%.4f"
    )

    print("\n================ MODEL COMPLEXITY ================")
    print(f"Input size : {dummy_input.shape}")
    print(f"MACs       : {macs_fmt}")
    print(f"FLOPs      : {flops_fmt}")
    print(f"Params     : {params_fmt}")
    print("==================================================")

    return {
        "macs": macs,
        "flops": flops,
        "params": params,
        "macs_readable": macs_fmt,
        "flops_readable": flops_fmt,
        "params_readable": params_fmt
    }

    
# ============================================================
# FINAL TEST EVALUATION USING BEST MODEL
# ============================================================
save_dir = "comparative_model_4_results"
THRESHOLD=0.5

best_model = DAML_SMP(classes=1).to(device)
best_model.load_state_dict(torch.load(best_model_path, map_location=device))
best_model.eval()

final_summary_csv = os.path.join(
    save_dir,
    "Comparative_model_4_final_test_metrics.csv"
)

final_result, final_per_image_df = evaluate_segmentation_model_pytorch(
    model=best_model,
    data_loader=test_loader,
    criterion=criterion,
    device=device,
    threshold=THRESHOLD,
    save_csv_path=final_summary_csv,
    model_name="DAML_SMP"
)

# ============================================================
# SAVE FINAL TEST IMAGE RESULTS
# ============================================================

test_image_output_dir = os.path.join(
    save_dir,
    "test_images"
)

save_test_image_results_pytorch(
    model=best_model,
    data_loader=test_loader,
    device=device,
    output_dir=test_image_output_dir,
    threshold=THRESHOLD,
    max_save=None,
    model_name="DAML_SMP",
    mean=None,
    std=None
)

complexity = calculate_flops_pytorch(
    model=best_model,
    input_size=(3, 224, 224),
    device=device
)

flops_csv = os.path.join(save_dir, "Comparative_model_4_flops_params.csv")

pd.DataFrame([{
    "model": "DAML_SMP",
    "input_size": "3x224x224",
    "macs": complexity["macs"],
    "flops": complexity["flops"],
    "params": complexity["params"],
    "macs_readable": complexity["macs_readable"],
    "flops_readable": complexity["flops_readable"],
    "params_readable": complexity["params_readable"]
}]).to_csv(flops_csv, index=False)

print(f"FLOPs and params saved to: {flops_csv}")

print("\n================ FINAL TEST SUMMARY ================")
print(final_result)
print(f"\nTest image results saved at: {test_image_output_dir}")
#%%Model 5 (SwishRes-U-Net) https://doi.org/10.1016/j.bspc.2024.107048
import os
import time
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# CONFIG
# ============================================================

SEED = 42
EPOCHS = 150
THRESHOLD = 0.5
LR = 1e-4
WEIGHT_DECAY = 1e-5

SAVE_DIR = "comparative_model_5_results"
MODEL_NAME = "DAML_SMP_TwoStage_scSE_ASPP"

os.makedirs(SAVE_DIR, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


def seed_worker(worker_id):
    worker_seed = SEED + worker_id
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ============================================================
# MODEL BLOCKS
# ============================================================

class Swish(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(x)


class scSE(nn.Module):
    """
    Spatial-Channel Squeeze-and-Excitation.
    reduction dibuat aman supaya tidak menghasilkan 0 channel.
    """
    def __init__(self, in_channels, reduction=2):
        super().__init__()
        hidden = max(in_channels // reduction, 4)

        self.cSE = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, hidden, kernel_size=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

        self.sSE = nn.Sequential(
            nn.Conv2d(in_channels, 1, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.cSE(x) + x * self.sSE(x)


class ASPP(nn.Module):
    """
    ASPP fleksibel untuk berbagai ukuran input.
    Tidak memakai Upsample statis 192//4.
    """
    def __init__(self, in_channels, out_channels, dilations=(1, 6, 12, 18)):
        super().__init__()

        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            Swish()
        )

        self.b1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            Swish()
        )

        self.b2 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=dilations[1],
                dilation=dilations[1],
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            Swish()
        )

        self.b3 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=dilations[2],
                dilation=dilations[2],
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            Swish()
        )

        self.b4 = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=dilations[3],
                dilation=dilations[3],
                bias=False
            ),
            nn.BatchNorm2d(out_channels),
            Swish()
        )

        self.project = nn.Sequential(
            nn.Conv2d(5 * out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            Swish()
        )

    def forward(self, x):
        size = x.shape[-2:]

        b0 = self.global_pool(x)
        b0 = F.interpolate(b0, size=size, mode="bilinear", align_corners=False)

        feat = torch.cat([
            b0,
            self.b1(x),
            self.b2(x),
            self.b3(x),
            self.b4(x)
        ], dim=1)

        return self.project(feat)


class SwishResBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.0):
        super().__init__()

        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            Swish(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch)
        ]

        if dropout > 0:
            layers.append(nn.Dropout2d(dropout))

        self.conv = nn.Sequential(*layers)

        if in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_ch)
            )
        else:
            self.shortcut = nn.Identity()

        self.swish = Swish()
        self.scse = scSE(out_ch)

    def forward(self, x):
        x = self.conv(x) + self.shortcut(x)
        x = self.swish(x)
        x = self.scse(x)
        return x


class DAML_SMP(nn.Module):
    """
    Two-stage scSE-ASPP segmentation model.

    Penting:
    - Output forward adalah raw logits.
    - Jangan memakai sigmoid di output jika loss = BCEWithLogitsLoss.
    - Sigmoid hanya dipakai saat inference/evaluation.
    """
    def __init__(self, classes=1, base=64):
        super().__init__()

        c1 = base
        c2 = base * 2

        # Stage 1
        self.enc1_1 = SwishResBlock(3, c1)
        self.pool = nn.MaxPool2d(2)
        self.enc1_2 = SwishResBlock(c1, c2)
        self.aspp1 = ASPP(c2, c2)
        self.dec1 = SwishResBlock(c2 + c1, c1)

        # Auxiliary attention mask for input refinement.
        # Sigmoid di sini boleh karena ini bukan output final untuk BCEWithLogitsLoss.
        self.final_mask1 = nn.Sequential(
            nn.Conv2d(c1, 3, kernel_size=1),
            nn.Sigmoid()
        )

        # Stage 2
        self.enc2_1 = SwishResBlock(3, c1)
        self.enc2_2 = SwishResBlock(c1, c2)
        self.aspp2 = ASPP(c2, c2)
        self.dec2 = SwishResBlock(c2 + c1, c1)

        # Final segmentation head: raw logits
        self.out = nn.Conv2d(c1, classes, kernel_size=1)

    @staticmethod
    def resize_like(src, ref):
        if src.shape[-2:] == ref.shape[-2:]:
            return src
        return F.interpolate(src, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        # Stage 1
        e11 = self.enc1_1(x)
        e12 = self.enc1_2(self.pool(e11))
        a1 = self.aspp1(e12)
        a1_up = self.resize_like(a1, e11)
        d1 = self.dec1(torch.cat([a1_up, e11], dim=1))
        mask1 = self.final_mask1(d1)

        # Refined image for stage 2
        x2 = x * mask1

        # Stage 2
        e21 = self.enc2_1(x2)
        e22 = self.enc2_2(self.pool(e21))
        a2 = self.aspp2(e22)
        a2_up = self.resize_like(a2, e21)
        d2 = self.dec2(torch.cat([a2_up, e21], dim=1))

        logits = self.out(d2)
        return logits


# ============================================================
# METRICS AND UTILITIES
# ============================================================

def _unpack_batch(batch):
    if isinstance(batch, (list, tuple)):
        if len(batch) == 2:
            imgs, masks = batch
            paths = None
        elif len(batch) >= 3:
            imgs, masks, paths = batch[0], batch[1], batch[2]
        else:
            raise ValueError("Format batch tidak valid.")
    else:
        raise ValueError("Batch harus berupa tuple/list: (imgs, masks) atau (imgs, masks, paths).")

    return imgs, masks, paths


def prepare_masks_for_bce(masks, preds=None):
    """
    Membuat mask aman untuk BCEWithLogitsLoss:
    - Shape menjadi [B, 1, H, W]
    - Nilai menjadi 0/1 meskipun mask berasal dari 0/255
    - Ukuran disamakan dengan prediksi jika diperlukan
    """
    if masks.ndim == 3:
        masks = masks.unsqueeze(1)

    masks = masks.float()

    if masks.max() > 1.0:
        masks = masks / 255.0

    masks = (masks >= 0.5).float()

    if preds is not None and masks.shape[-2:] != preds.shape[-2:]:
        masks = F.interpolate(masks, size=preds.shape[-2:], mode="nearest")

    return masks


def calculate_binary_confusion(pred_bin, true_bin):
    pred_bin = pred_bin.bool()
    true_bin = true_bin.bool()

    tp = torch.logical_and(pred_bin, true_bin).sum().item()
    fp = torch.logical_and(pred_bin, ~true_bin).sum().item()
    fn = torch.logical_and(~pred_bin, true_bin).sum().item()
    tn = torch.logical_and(~pred_bin, ~true_bin).sum().item()

    return tp, fp, fn, tn


def metrics_from_confusion(tp, fp, fn, tn, eps=1e-7):
    return {
        "dice": (2 * tp + eps) / (2 * tp + fp + fn + eps),
        "iou": (tp + eps) / (tp + fp + fn + eps),
        "precision": (tp + eps) / (tp + fp + eps),
        "recall": (tp + eps) / (tp + fn + eps),
        "specificity": (tn + eps) / (tn + fp + eps),
        "accuracy": (tp + tn + eps) / (tp + tn + fp + fn + eps),
    }


def evaluate_segmentation_model_pytorch(
    model,
    data_loader,
    criterion=None,
    device="cuda",
    threshold=0.5,
    save_csv_path=None,
    model_name=MODEL_NAME
):
    model.eval()

    total_loss = 0.0
    total_batches = 0

    total_tp = total_fp = total_fn = total_tn = 0
    total_images = 0
    total_inference_time = 0.0

    total_prob_sum = 0.0
    total_pixels = 0
    total_pred_pos = 0
    total_gt_pos = 0

    per_image_rows = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            imgs, masks, paths = _unpack_batch(batch)

            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            if device.type == "cuda":
                torch.cuda.synchronize()

            start_time = time.time()
            logits = model(imgs)

            if device.type == "cuda":
                torch.cuda.synchronize()

            inference_time = time.time() - start_time
            total_inference_time += inference_time

            masks = prepare_masks_for_bce(masks, logits)

            if criterion is not None:
                loss = criterion(logits, masks)
                total_loss += loss.item()
                total_batches += 1

            probs = torch.sigmoid(logits)
            pred_bin = (probs >= threshold).float()
            true_bin = masks

            tp, fp, fn, tn = calculate_binary_confusion(pred_bin, true_bin)
            total_tp += tp
            total_fp += fp
            total_fn += fn
            total_tn += tn

            batch_size = imgs.size(0)
            total_images += batch_size

            total_prob_sum += probs.sum().item()
            total_pixels += probs.numel()
            total_pred_pos += pred_bin.sum().item()
            total_gt_pos += true_bin.sum().item()

            for i in range(batch_size):
                img_pred = pred_bin[i:i + 1]
                img_true = true_bin[i:i + 1]
                img_tp, img_fp, img_fn, img_tn = calculate_binary_confusion(img_pred, img_true)
                img_metrics = metrics_from_confusion(img_tp, img_fp, img_fn, img_tn)

                if paths is not None and isinstance(paths, (list, tuple)):
                    image_name = os.path.basename(str(paths[i]))
                else:
                    image_name = f"batch_{batch_idx}_image_{i}"

                per_image_rows.append({
                    "model": model_name,
                    "image": image_name,
                    "threshold": threshold,
                    **img_metrics
                })

    dataset_metrics = metrics_from_confusion(total_tp, total_fp, total_fn, total_tn)
    avg_loss = total_loss / max(total_batches, 1) if criterion is not None else None
    avg_inference_time = total_inference_time / max(total_images, 1)

    prob_mean = total_prob_sum / max(total_pixels, 1)
    pred_positive_ratio = total_pred_pos / max(total_pixels, 1)
    gt_positive_ratio = total_gt_pos / max(total_pixels, 1)

    result = {
        "model": model_name,
        "threshold": threshold,
        "loss": avg_loss,
        **dataset_metrics,
        "avg_inference_time_sec_per_image": avg_inference_time,
        "prob_mean": prob_mean,
        "pred_positive_ratio": pred_positive_ratio,
        "gt_positive_ratio": gt_positive_ratio,
        "num_images": total_images
    }

    print("\n================ EVALUATION RESULT ================")
    print(f"Model        : {model_name}")
    print(f"Threshold    : {threshold:.2f}")
    if avg_loss is not None:
        print(f"Loss         : {avg_loss:.4f}")
    print(f"Dice         : {result['dice']:.4f}")
    print(f"IoU          : {result['iou']:.4f}")
    print(f"Precision    : {result['precision']:.4f}")
    print(f"Recall       : {result['recall']:.4f}")
    print(f"Specificity  : {result['specificity']:.4f}")
    print(f"Accuracy     : {result['accuracy']:.4f}")
    print(f"Prob mean    : {prob_mean:.4f}")
    print(f"Pred+ ratio  : {pred_positive_ratio:.4f}")
    print(f"GT+ ratio    : {gt_positive_ratio:.4f}")
    print(f"Inference    : {avg_inference_time:.6f} sec/image")
    print(f"Total Images : {total_images}")

    df_per_image = pd.DataFrame(per_image_rows)

    if save_csv_path is not None:
        save_dir = os.path.dirname(save_csv_path)
        if save_dir:
            os.makedirs(save_dir, exist_ok=True)

        pd.DataFrame([result]).to_csv(save_csv_path, index=False)
        df_per_image.to_csv(save_csv_path.replace(".csv", "_per_image.csv"), index=False)
        print(f"\nSummary metrics saved to   : {save_csv_path}")
        print(f"Per-image metrics saved to : {save_csv_path.replace('.csv', '_per_image.csv')}")

    return result, df_per_image


# ============================================================
# TRAINING
# ============================================================

def train_model(train_loader, test_loader, val_loader=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DAML_SMP(classes=1).to(device)

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=10)

    best_model_path = os.path.join(SAVE_DIR, "Comparative_model_5_dataset_new_best.pth")
    last_model_path = os.path.join(SAVE_DIR, "Comparative_model_5_dataset_new_last.pth")
    history_csv = os.path.join(SAVE_DIR, "Comparative_model_5_training_history.csv")
    final_csv = os.path.join(SAVE_DIR, "Comparative_model_5_final_test_metrics.csv")

    train_losses = []
    val_losses = []
    history_rows = []
    best_dice = -1.0

    eval_loader = val_loader if val_loader is not None else test_loader

    for epoch in range(EPOCHS):
        start_time = time.time()
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            imgs, masks, _ = _unpack_batch(batch)
            imgs = imgs.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            logits = model(imgs)
            masks = prepare_masks_for_bce(masks, logits)
            loss = criterion(logits, masks)

            loss.backward()
            optimizer.step()
            running_loss += loss.item()

        train_loss = running_loss / max(len(train_loader), 1)
        train_losses.append(train_loss)

        val_result, _ = evaluate_segmentation_model_pytorch(
            model=model,
            data_loader=eval_loader,
            criterion=criterion,
            device=device,
            threshold=THRESHOLD,
            save_csv_path=None,
            model_name=f"{MODEL_NAME}_validation"
        )

        val_loss = val_result["loss"]
        val_losses.append(val_loss)

        scheduler.step()
        epoch_duration = time.time() - start_time

        current_dice = val_result["dice"]
        if current_dice > best_dice:
            best_dice = current_dice
            torch.save(model.state_dict(), best_model_path)
            best_status = "Best model updated"
        else:
            best_status = ""

        history_rows.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "dice": val_result["dice"],
            "iou": val_result["iou"],
            "precision": val_result["precision"],
            "recall": val_result["recall"],
            "specificity": val_result["specificity"],
            "accuracy": val_result["accuracy"],
            "prob_mean": val_result["prob_mean"],
            "pred_positive_ratio": val_result["pred_positive_ratio"],
            "gt_positive_ratio": val_result["gt_positive_ratio"],
            "avg_inference_time_sec_per_image": val_result["avg_inference_time_sec_per_image"],
            "epoch_time_sec": epoch_duration,
            "lr": optimizer.param_groups[0]["lr"]
        })

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Dice: {val_result['dice']:.4f} | "
            f"IoU: {val_result['iou']:.4f} | "
            f"Precision: {val_result['precision']:.4f} | "
            f"Recall: {val_result['recall']:.4f} | "
            f"Pred+: {val_result['pred_positive_ratio']:.4f} | "
            f"GT+: {val_result['gt_positive_ratio']:.4f} | "
            f"Time: {epoch_duration:.2f}s | "
            f"{best_status}"
        )

    torch.save(model.state_dict(), last_model_path)
    pd.DataFrame(history_rows).to_csv(history_csv, index=False)

    print("\nTraining completed.")
    print(f"Best model saved at : {best_model_path}")
    print(f"Last model saved at : {last_model_path}")
    print(f"History saved at    : {history_csv}")

    # Final test evaluation using best model
    best_model = DAML_SMP(classes=1).to(device)
    best_model.load_state_dict(torch.load(best_model_path, map_location=device))
    best_model.eval()

    final_result, final_per_image = evaluate_segmentation_model_pytorch(
        model=best_model,
        data_loader=test_loader,
        criterion=criterion,
        device=device,
        threshold=THRESHOLD,
        save_csv_path=final_csv,
        model_name=MODEL_NAME
    )

    print("\n================ FINAL TEST SUMMARY ================")
    print(final_result)

    return best_model, final_result, final_per_image


# ============================================================
# RUN
# ============================================================
# Kode ini mengasumsikan train_loader dan test_loader sudah dibuat sebelumnya.
# Jika Anda punya val_loader, fungsi akan memakainya untuk validasi.

if __name__ == "__main__":
    if "train_loader" not in globals() or "test_loader" not in globals():
        raise RuntimeError(
            "train_loader dan test_loader belum ditemukan. "
            "Jalankan/definisikan DataLoader terlebih dahulu sebelum menjalankan script ini."
        )

    val_loader_obj = globals().get("val_loader", None)
    train_model(train_loader=train_loader, test_loader=test_loader, val_loader=val_loader_obj)


#%%
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
from thop import profile, clever_format

# ============================================================
# SAVE TEST IMAGE RESULTS FOR PYTORCH SEGMENTATION
# ============================================================

def tensor_to_numpy_image(img_tensor, mean=None, std=None):
    """
    Convert tensor image [C,H,W] ke numpy image [H,W,C].
    Jika memakai ImageNet normalization, isi mean dan std.
    """
    img = img_tensor.detach().cpu().float()

    if img.ndim == 4:
        img = img[0]

    # [C,H,W] -> [H,W,C]
    img = img.permute(1, 2, 0).numpy()

    if mean is not None and std is not None:
        mean = np.array(mean).reshape(1, 1, 3)
        std = np.array(std).reshape(1, 1, 3)
        img = img * std + mean

    img = np.clip(img, 0, 1)
    return img


def tensor_to_numpy_mask(mask_tensor):
    """
    Convert mask tensor [1,H,W] atau [H,W] ke numpy [H,W].
    """
    mask = mask_tensor.detach().cpu().float()

    if mask.ndim == 4:
        mask = mask[0]

    if mask.ndim == 3:
        mask = mask.squeeze(0)

    mask = mask.numpy()
    mask = np.clip(mask, 0, 1)
    return mask


def create_overlay_image(image_np, mask_np, alpha=0.45):
    """
    Overlay mask merah di atas original image.
    image_np: [H,W,3], range 0-1
    mask_np : [H,W], range 0/1
    """
    image_np = np.clip(image_np, 0, 1)

    overlay = image_np.copy()
    red_mask = np.zeros_like(image_np)
    red_mask[..., 0] = 1.0

    mask_bool = mask_np > 0.5
    overlay[mask_bool] = (
        (1 - alpha) * image_np[mask_bool] +
        alpha * red_mask[mask_bool]
    )

    overlay = np.clip(overlay, 0, 1)
    return overlay

def normalize_mask_shape(masks, preds):
    """
    Pastikan shape mask sama dengan prediksi.
    Umumnya:
    preds: [B, 1, H, W]
    masks: [B, H, W] atau [B, 1, H, W]
    """
    if masks.ndim == 3:
        masks = masks.unsqueeze(1)

    masks = masks.float()

    if masks.shape[-2:] != preds.shape[-2:]:
        masks = torch.nn.functional.interpolate(
            masks,
            size=preds.shape[-2:],
            mode="nearest"
        )

    return masks

def save_test_image_results_pytorch(
    model,
    data_loader,
    device,
    output_dir,
    threshold=0.5,
    max_save=None,
    model_name="DAML_SMP",
    mean=None,
    std=None
):
    """
    Menyimpan hasil visual test image:
    original, ground truth, prediction, probability map, overlay, comparison.

    Catatan:
    - Model diasumsikan output logits.
    - Karena training memakai BCEWithLogitsLoss, prediksi harus melewati sigmoid.
    """

    model.eval()

    pred_dir = os.path.join(output_dir, "pred_masks")
    gt_dir = os.path.join(output_dir, "gt_masks")
    prob_dir = os.path.join(output_dir, "prob_maps")
    overlay_dir = os.path.join(output_dir, "overlays")
    comparison_dir = os.path.join(output_dir, "comparison")

    for d in [pred_dir, gt_dir, prob_dir, overlay_dir, comparison_dir]:
        os.makedirs(d, exist_ok=True)

    saved_count = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            imgs, masks, paths = _unpack_batch(batch)

            imgs = imgs.to(device)
            masks = masks.to(device).float()

            logits = model(imgs)
            masks = normalize_mask_shape(masks, logits)

            probs = torch.sigmoid(logits)
            preds = (probs >= threshold).float()

            batch_size = imgs.size(0)

            for i in range(batch_size):
                if max_save is not None and saved_count >= max_save:
                    print(f"\nSaved {saved_count} test image results to: {output_dir}")
                    return

                img_np = tensor_to_numpy_image(
                    imgs[i],
                    mean=mean,
                    std=std
                )

                gt_np = tensor_to_numpy_mask(masks[i])
                prob_np = tensor_to_numpy_mask(probs[i])
                pred_np = tensor_to_numpy_mask(preds[i])

                if paths is not None:
                    if isinstance(paths, (list, tuple)):
                        base_name = os.path.splitext(os.path.basename(str(paths[i])))[0]
                    else:
                        base_name = f"batch_{batch_idx}_image_{i}"
                else:
                    base_name = f"batch_{batch_idx}_image_{i}"

                # Save GT mask
                gt_save = (gt_np * 255).astype(np.uint8)
                Image.fromarray(gt_save).save(
                    os.path.join(gt_dir, f"{base_name}_gt.png")
                )

                # Save prediction mask
                pred_save = (pred_np * 255).astype(np.uint8)
                Image.fromarray(pred_save).save(
                    os.path.join(pred_dir, f"{base_name}_pred.png")
                )

                # Save probability map
                prob_save = (prob_np * 255).astype(np.uint8)
                Image.fromarray(prob_save).save(
                    os.path.join(prob_dir, f"{base_name}_prob.png")
                )

                # Save overlay
                overlay_np = create_overlay_image(img_np, pred_np, alpha=0.45)
                overlay_save = (overlay_np * 255).astype(np.uint8)
                Image.fromarray(overlay_save).save(
                    os.path.join(overlay_dir, f"{base_name}_overlay.png")
                )

                # Save comparison figure
                plt.figure(figsize=(16, 4))

                plt.subplot(1, 5, 1)
                plt.imshow(img_np)
                plt.title("Original Image")
                plt.axis("off")

                plt.subplot(1, 5, 2)
                plt.imshow(gt_np, cmap="gray")
                plt.title("Ground Truth")
                plt.axis("off")

                plt.subplot(1, 5, 3)
                plt.imshow(prob_np, cmap="gray")
                plt.title("Probability Map")
                plt.axis("off")

                plt.subplot(1, 5, 4)
                plt.imshow(pred_np, cmap="gray")
                plt.title(f"Prediction\nThreshold={threshold}")
                plt.axis("off")

                plt.subplot(1, 5, 5)
                plt.imshow(overlay_np)
                plt.title("Prediction Overlay")
                plt.axis("off")

                plt.suptitle(f"{model_name} - {base_name}", fontsize=14)
                plt.tight_layout()

                comparison_path = os.path.join(
                    comparison_dir,
                    f"{base_name}_comparison.png"
                )

                plt.savefig(comparison_path, dpi=300, bbox_inches="tight")
                plt.close()

                saved_count += 1

    print(f"\nSaved {saved_count} test image results to: {output_dir}")
    
def calculate_flops_pytorch(model, input_size=(3, 224, 224), device="cuda"):
    model.eval()
    model.to(device)

    dummy_input = torch.randn(1, *input_size).to(device)

    macs, params = profile(
        model,
        inputs=(dummy_input,),
        verbose=False
    )

    flops = 2 * macs

    macs_fmt, flops_fmt, params_fmt = clever_format(
        [macs, flops, params],
        "%.4f"
    )

    print("\n================ MODEL COMPLEXITY ================")
    print(f"Input size : {dummy_input.shape}")
    print(f"MACs       : {macs_fmt}")
    print(f"FLOPs      : {flops_fmt}")
    print(f"Params     : {params_fmt}")
    print("==================================================")

    return {
        "macs": macs,
        "flops": flops,
        "params": params,
        "macs_readable": macs_fmt,
        "flops_readable": flops_fmt,
        "params_readable": params_fmt
    }

    
# ============================================================
# FINAL TEST EVALUATION USING BEST MODEL
# ============================================================
save_dir = "comparative_model_5_results"
THRESHOLD=0.5
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
best_model_path = os.path.join(save_dir, "Comparative_model_5_dataset_new_best.pth")
criterion = nn.BCEWithLogitsLoss()
best_model = DAML_SMP(classes=1).to(device)
best_model.load_state_dict(torch.load(best_model_path, map_location=device))
best_model.eval()

final_summary_csv = os.path.join(
    save_dir,
    "Comparative_model_5_final_test_metrics.csv"
)

final_result, final_per_image_df = evaluate_segmentation_model_pytorch(
    model=best_model,
    data_loader=test_loader,
    criterion=criterion,
    device=device,
    threshold=THRESHOLD,
    save_csv_path=final_summary_csv,
    model_name="DAML_SMP"
)

# ============================================================
# SAVE FINAL TEST IMAGE RESULTS
# ============================================================

test_image_output_dir = os.path.join(
    save_dir,
    "test_images"
)

save_test_image_results_pytorch(
    model=best_model,
    data_loader=test_loader,
    device=device,
    output_dir=test_image_output_dir,
    threshold=THRESHOLD,
    max_save=None,
    model_name="DAML_SMP",
    mean=None,
    std=None
)

complexity = calculate_flops_pytorch(
    model=best_model,
    input_size=(3, 224, 224),
    device=device
)

flops_csv = os.path.join(save_dir, "Comparative_model_5_flops_params.csv")

pd.DataFrame([{
    "model": "DAML_SMP",
    "input_size": "3x224x224",
    "macs": complexity["macs"],
    "flops": complexity["flops"],
    "params": complexity["params"],
    "macs_readable": complexity["macs_readable"],
    "flops_readable": complexity["flops_readable"],
    "params_readable": complexity["params_readable"]
}]).to_csv(flops_csv, index=False)

print(f"FLOPs and params saved to: {flops_csv}")

print("\n================ FINAL TEST SUMMARY ================")
print(final_result)
print(f"\nTest image results saved at: {test_image_output_dir}")
    
#%%Model 6 (Internet service for wound) https://doi.org/10.1016/j.bbe.2022.11.004
import os
import time
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)


# ============================================================
# MODEL BLOCKS
# ============================================================

class SeparableConv2d(nn.Module):
    """
    Depthwise separable convolution:
    depthwise conv + pointwise conv.
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()

        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=False
        )

        self.pointwise = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            bias=False
        )

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


def resize_like(x, ref, mode="nearest"):
    """
    Resize x agar spatial size sama dengan ref.
    Ini membuat model lebih aman untuk input selain 192x192,
    selama ukuran input masih masuk akal untuk downsampling.
    """
    if x.shape[-2:] != ref.shape[-2:]:
        if mode in ["bilinear", "bicubic"]:
            x = F.interpolate(x, size=ref.shape[-2:], mode=mode, align_corners=False)
        else:
            x = F.interpolate(x, size=ref.shape[-2:], mode=mode)
    return x


class DAML_SMP(nn.Module):
    """
    Corrected DAML_SMP.

    Perbaikan penting:
    1. Output model adalah raw logits, bukan sigmoid probability.
    2. Cocok dengan nn.BCEWithLogitsLoss atau DiceBCEWithLogitsLoss.
    3. Shape decoder dibuat lebih robust dengan resize_like().
    """
    def __init__(self, classes=1):
        super().__init__()

        # -------------------------
        # ENCODER
        # -------------------------
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)

        self.sep_conv1 = SeparableConv2d(32, 64)
        self.bn2 = nn.BatchNorm2d(64)
        self.sep_conv2 = SeparableConv2d(64, 64)
        self.bn3 = nn.BatchNorm2d(64)
        self.res_conv1 = nn.Conv2d(32, 64, kernel_size=1, stride=2, bias=False)

        self.sep_conv3 = SeparableConv2d(64, 128)
        self.bn4 = nn.BatchNorm2d(128)
        self.sep_conv4 = SeparableConv2d(128, 128)
        self.bn5 = nn.BatchNorm2d(128)
        self.res_conv2 = nn.Conv2d(64, 128, kernel_size=1, stride=2, bias=False)

        self.sep_conv5 = SeparableConv2d(128, 256)
        self.bn6 = nn.BatchNorm2d(256)
        self.sep_conv6 = SeparableConv2d(256, 256)
        self.bn7 = nn.BatchNorm2d(256)
        self.res_conv3 = nn.Conv2d(128, 256, kernel_size=1, stride=2, bias=False)

        # -------------------------
        # DECODER / BOTTLENECK
        # -------------------------
        self.up_trans1 = nn.ConvTranspose2d(256, 256, kernel_size=3, padding=1, bias=False)
        self.up_trans2 = nn.ConvTranspose2d(256, 256, kernel_size=3, padding=1, bias=False)

        self.up_sample1 = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv_dec1 = nn.Conv2d(256, 256, kernel_size=3, padding=1, bias=False)

        self.up_trans3 = nn.ConvTranspose2d(256, 128, kernel_size=3, padding=1, bias=False)
        self.up_trans4 = nn.ConvTranspose2d(128, 128, kernel_size=3, padding=1, bias=False)

        self.up_sample2 = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv_dec2 = nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False)

        self.up_trans5 = nn.ConvTranspose2d(128, 64, kernel_size=3, padding=1, bias=False)
        self.up_trans6 = nn.ConvTranspose2d(64, 64, kernel_size=3, padding=1, bias=False)

        self.up_sample3 = nn.Upsample(scale_factor=2, mode="nearest")
        self.conv_dec3 = nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False)

        self.final_up_trans1 = nn.ConvTranspose2d(64, 32, kernel_size=3, padding=1, bias=False)
        self.final_up_trans2 = nn.ConvTranspose2d(32, 32, kernel_size=3, padding=1, bias=False)

        self.final_up_sample = nn.Upsample(scale_factor=2, mode="nearest")
        self.final_conv_branch = nn.Conv2d(64, 32, kernel_size=3, padding=1, bias=False)

        self.output_layer = nn.Conv2d(32, classes, kernel_size=3, padding=1)

    def forward(self, x):
        input_size = x.shape[-2:]

        # -------------------------
        # Encoder
        # -------------------------
        x1 = F.relu(self.bn1(self.conv1(x)), inplace=True)

        s1 = F.relu(self.bn2(self.sep_conv1(x1)), inplace=True)
        s1 = self.bn3(self.sep_conv2(s1))

        s1_pool = F.max_pool2d(s1, kernel_size=2)
        r1 = self.res_conv1(x1)
        r1 = resize_like(r1, s1_pool)
        add0 = F.relu(s1_pool + r1, inplace=True)

        s2 = F.relu(self.bn4(self.sep_conv3(add0)), inplace=True)
        s2 = self.bn5(self.sep_conv4(s2))

        s2_pool = F.max_pool2d(s2, kernel_size=2)
        r2 = self.res_conv2(add0)
        r2 = resize_like(r2, s2_pool)
        add1 = F.relu(s2_pool + r2, inplace=True)

        s3 = F.relu(self.bn6(self.sep_conv5(add1)), inplace=True)
        s3 = self.bn7(self.sep_conv6(s3))

        s3_pool = F.max_pool2d(s3, kernel_size=2)
        r3 = self.res_conv3(add1)
        r3 = resize_like(r3, s3_pool)
        add2 = F.relu(s3_pool + r3, inplace=True)

        # -------------------------
        # Decoder
        # -------------------------
        d1 = F.relu(self.up_trans1(add2), inplace=True)
        d1 = F.relu(self.up_trans2(d1), inplace=True)

        main3 = self.up_sample1(d1)
        branch3 = self.conv_dec1(self.up_sample1(add2))
        branch3 = resize_like(branch3, main3)
        add3 = F.relu(main3 + branch3, inplace=True)

        d2 = F.relu(self.up_trans3(add3), inplace=True)
        d2 = F.relu(self.up_trans4(d2), inplace=True)

        main4 = self.up_sample2(d2)
        branch4 = self.conv_dec2(self.up_sample2(add3))
        branch4 = resize_like(branch4, main4)
        add4 = F.relu(main4 + branch4, inplace=True)

        d3 = F.relu(self.up_trans5(add4), inplace=True)
        d3 = F.relu(self.up_trans6(d3), inplace=True)

        main5 = self.up_sample3(d3)
        branch5 = self.conv_dec3(self.up_sample3(add4))
        branch5 = resize_like(branch5, main5)
        add5 = F.relu(main5 + branch5, inplace=True)

        d4 = F.relu(self.final_up_trans1(add5), inplace=True)
        d4 = F.relu(self.final_up_trans2(d4), inplace=True)

        main6 = self.final_up_sample(d4)
        branch6 = self.final_conv_branch(self.final_up_sample(add5))
        branch6 = resize_like(branch6, main6)
        add6 = F.relu(main6 + branch6, inplace=True)

        logits = self.output_layer(add6)

        # Pastikan output selalu sama dengan ukuran input.
        if logits.shape[-2:] != input_size:
            logits = F.interpolate(
                logits,
                size=input_size,
                mode="bilinear",
                align_corners=False
            )

        # Penting:
        # Jangan pakai sigmoid di sini jika loss = BCEWithLogitsLoss.
        return logits


# ============================================================
# LOSS FUNCTIONS
# ============================================================

class DiceBCEWithLogitsLoss(nn.Module):
    """
    Kombinasi BCEWithLogits + Dice loss.
    Input harus raw logits.
    """
    def __init__(self, smooth=1e-6, bce_weight=1.0, dice_weight=1.0):
        super().__init__()
        self.smooth = smooth
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits, targets):
        targets = prepare_masks_for_bce(targets, logits)

        bce_loss = self.bce(logits, targets)

        probs = torch.sigmoid(logits)
        probs = probs.view(-1)
        targets = targets.view(-1)

        intersection = (probs * targets).sum()
        dice_score = (2.0 * intersection + self.smooth) / (
            probs.sum() + targets.sum() + self.smooth
        )
        dice_loss = 1.0 - dice_score

        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


# ============================================================
# DATA / MASK UTILS
# ============================================================

def _unpack_batch(batch):
    """
    Mendukung DataLoader dengan format:
    1. (imgs, masks)
    2. (imgs, masks, paths)
    """
    if isinstance(batch, (list, tuple)):
        if len(batch) == 2:
            imgs, masks = batch
            paths = None
        elif len(batch) >= 3:
            imgs, masks, paths = batch[0], batch[1], batch[2]
        else:
            raise ValueError("Format batch tidak valid.")
    else:
        raise ValueError("Batch harus berupa tuple/list: (imgs, masks) atau (imgs, masks, paths).")

    return imgs, masks, paths


def normalize_mask_shape(masks, preds):
    """
    Pastikan shape mask sama dengan prediksi.
    Pred umumnya: [B, 1, H, W].
    Mask bisa: [B, H, W] atau [B, 1, H, W].
    """
    if masks.ndim == 3:
        masks = masks.unsqueeze(1)

    masks = masks.float()

    if masks.shape[-2:] != preds.shape[-2:]:
        masks = F.interpolate(
            masks,
            size=preds.shape[-2:],
            mode="nearest"
        )

    return masks


def prepare_masks_for_bce(masks, preds=None):
    """
    Aman untuk mask 0/1 atau 0/255.
    Output selalu float binary 0/1.
    """
    if preds is not None:
        masks = normalize_mask_shape(masks, preds)
    else:
        if masks.ndim == 3:
            masks = masks.unsqueeze(1)
        masks = masks.float()

    if masks.max() > 1.0:
        masks = masks / 255.0

    masks = (masks >= 0.5).float()
    return masks


# ============================================================
# METRICS
# ============================================================

def calculate_binary_confusion(pred_bin, true_bin):
    pred_bin = pred_bin.bool()
    true_bin = true_bin.bool()

    tp = torch.logical_and(pred_bin, true_bin).sum().item()
    fp = torch.logical_and(pred_bin, torch.logical_not(true_bin)).sum().item()
    fn = torch.logical_and(torch.logical_not(pred_bin), true_bin).sum().item()
    tn = torch.logical_and(torch.logical_not(pred_bin), torch.logical_not(true_bin)).sum().item()

    return tp, fp, fn, tn


def metrics_from_confusion(tp, fp, fn, tn, eps=1e-7):
    dice = (2 * tp + eps) / (2 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    specificity = (tn + eps) / (tn + fp + eps)
    accuracy = (tp + tn + eps) / (tp + tn + fp + fn + eps)

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "accuracy": accuracy
    }


def evaluate_segmentation_model_pytorch(
    model,
    data_loader,
    criterion=None,
    device="cuda",
    threshold=0.5,
    save_csv_path=None,
    model_name="DAML_SMP"
):
    model.eval()

    total_loss = 0.0
    total_batches = 0

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_tn = 0

    total_images = 0
    total_inference_time = 0.0

    total_prob_mean = 0.0
    total_pred_positive_ratio = 0.0
    total_gt_positive_ratio = 0.0
    debug_batches = 0

    per_image_rows = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            imgs, masks, paths = _unpack_batch(batch)

            imgs = imgs.to(device)
            masks = masks.to(device).float()

            if device == "cuda":
                torch.cuda.synchronize()

            start_time = time.time()
            logits = model(imgs)

            if device == "cuda":
                torch.cuda.synchronize()

            end_time = time.time()

            inference_time = end_time - start_time
            total_inference_time += inference_time

            masks = prepare_masks_for_bce(masks, logits)

            if criterion is not None:
                loss = criterion(logits, masks)
                total_loss += loss.item()
                total_batches += 1

            probs = torch.sigmoid(logits)
            pred_bin = (probs >= threshold).float()
            true_bin = masks

            tp, fp, fn, tn = calculate_binary_confusion(pred_bin, true_bin)

            total_tp += tp
            total_fp += fp
            total_fn += fn
            total_tn += tn

            batch_size = imgs.size(0)
            total_images += batch_size

            total_prob_mean += probs.mean().item()
            total_pred_positive_ratio += pred_bin.mean().item()
            total_gt_positive_ratio += true_bin.mean().item()
            debug_batches += 1

            for i in range(batch_size):
                img_pred = pred_bin[i:i + 1]
                img_true = true_bin[i:i + 1]

                img_tp, img_fp, img_fn, img_tn = calculate_binary_confusion(img_pred, img_true)
                img_metrics = metrics_from_confusion(img_tp, img_fp, img_fn, img_tn)

                if paths is not None:
                    if isinstance(paths, (list, tuple)):
                        image_name = os.path.basename(str(paths[i]))
                    else:
                        image_name = str(paths)
                else:
                    image_name = f"batch_{batch_idx}_image_{i}"

                per_image_rows.append({
                    "model": model_name,
                    "image": image_name,
                    "threshold": threshold,
                    **img_metrics
                })

    dataset_metrics = metrics_from_confusion(total_tp, total_fp, total_fn, total_tn)

    avg_loss = total_loss / max(total_batches, 1) if criterion is not None else None
    avg_inference_time = total_inference_time / max(total_images, 1)

    avg_prob_mean = total_prob_mean / max(debug_batches, 1)
    avg_pred_positive_ratio = total_pred_positive_ratio / max(debug_batches, 1)
    avg_gt_positive_ratio = total_gt_positive_ratio / max(debug_batches, 1)

    result = {
        "model": model_name,
        "threshold": threshold,
        "loss": avg_loss,
        **dataset_metrics,
        "avg_inference_time_sec_per_image": avg_inference_time,
        "num_images": total_images,
        "prob_mean": avg_prob_mean,
        "pred_positive_ratio": avg_pred_positive_ratio,
        "gt_positive_ratio": avg_gt_positive_ratio
    }

    print("\n================ EVALUATION RESULT ================")
    print(f"Model        : {model_name}")
    print(f"Threshold    : {threshold:.2f}")

    if avg_loss is not None:
        print(f"Loss         : {avg_loss:.4f}")

    print(f"Dice         : {result['dice']:.4f}")
    print(f"IoU          : {result['iou']:.4f}")
    print(f"Precision    : {result['precision']:.4f}")
    print(f"Recall       : {result['recall']:.4f}")
    print(f"Specificity  : {result['specificity']:.4f}")
    print(f"Accuracy     : {result['accuracy']:.4f}")
    print(f"Inference    : {result['avg_inference_time_sec_per_image']:.6f} sec/image")
    print(f"Total Images : {result['num_images']}")
    print(f"Prob mean    : {result['prob_mean']:.4f}")
    print(f"Pred+ ratio  : {result['pred_positive_ratio']:.4f}")
    print(f"GT+ ratio    : {result['gt_positive_ratio']:.4f}")

    df_per_image = pd.DataFrame(per_image_rows)

    if save_csv_path is not None:
        out_dir = os.path.dirname(save_csv_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)

        summary_csv = save_csv_path
        per_image_csv = save_csv_path.replace(".csv", "_per_image.csv")

        pd.DataFrame([result]).to_csv(summary_csv, index=False)
        df_per_image.to_csv(per_image_csv, index=False)

        print(f"\nSummary metrics saved to   : {summary_csv}")
        print(f"Per-image metrics saved to : {per_image_csv}")

    return result, df_per_image


# ============================================================
# TRAINING
# ============================================================

def train_daml_smp(
    train_loader,
    test_loader,
    val_loader=None,
    epochs=150,
    threshold=0.5,
    lr=1e-4,
    weight_decay=1e-5,
    save_dir="comparative_model_6_results",
    model_name="DAML_SMP_model_6",
    use_dice_bce=True
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DAML_SMP(classes=1).to(device)

    if use_dice_bce:
        criterion = DiceBCEWithLogitsLoss()
    else:
        criterion = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs
    )

    os.makedirs(save_dir, exist_ok=True)

    best_model_path = os.path.join(save_dir, "Comparative_model_6_dataset1_new_best.pth")
    last_model_path = os.path.join(save_dir, "Comparative_model_6_dataset1_new_last.pth")

    train_losses = []
    val_losses = []
    history_rows = []

    best_dice = -1.0

    eval_loader = val_loader if val_loader is not None else test_loader

    for epoch in range(epochs):
        start_time = time.time()

        model.train()
        running_loss = 0.0

        for batch in train_loader:
            imgs, masks, _ = _unpack_batch(batch)

            imgs = imgs.to(device)
            masks = masks.to(device).float()

            optimizer.zero_grad(set_to_none=True)

            logits = model(imgs)
            masks = prepare_masks_for_bce(masks, logits)

            loss = criterion(logits, masks)

            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_loss = running_loss / max(len(train_loader), 1)
        train_losses.append(train_loss)

        val_result, _ = evaluate_segmentation_model_pytorch(
            model=model,
            data_loader=eval_loader,
            criterion=criterion,
            device=device,
            threshold=threshold,
            save_csv_path=None,
            model_name=f"{model_name}_validation"
        )

        val_loss = val_result["loss"]
        val_losses.append(val_loss)

        scheduler.step()

        epoch_duration = time.time() - start_time
        current_dice = val_result["dice"]

        if current_dice > best_dice:
            best_dice = current_dice
            torch.save(model.state_dict(), best_model_path)
            best_status = "Best model updated"
        else:
            best_status = ""

        history_rows.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "dice": val_result["dice"],
            "iou": val_result["iou"],
            "precision": val_result["precision"],
            "recall": val_result["recall"],
            "specificity": val_result["specificity"],
            "accuracy": val_result["accuracy"],
            "prob_mean": val_result["prob_mean"],
            "pred_positive_ratio": val_result["pred_positive_ratio"],
            "gt_positive_ratio": val_result["gt_positive_ratio"],
            "avg_inference_time_sec_per_image": val_result["avg_inference_time_sec_per_image"],
            "epoch_time_sec": epoch_duration,
            "lr": optimizer.param_groups[0]["lr"]
        })

        print(
            f"Epoch [{epoch + 1}/{epochs}] | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            f"Dice: {val_result['dice']:.4f} | "
            f"IoU: {val_result['iou']:.4f} | "
            f"Precision: {val_result['precision']:.4f} | "
            f"Recall: {val_result['recall']:.4f} | "
            f"Acc: {val_result['accuracy']:.4f} | "
            f"Pred+: {val_result['pred_positive_ratio']:.4f} | "
            f"GT+: {val_result['gt_positive_ratio']:.4f} | "
            f"Time: {epoch_duration:.2f}s | "
            f"{best_status}"
        )

    torch.save(model.state_dict(), last_model_path)

    history_df = pd.DataFrame(history_rows)
    history_csv = os.path.join(save_dir, "Comparative_model_6_training_history.csv")
    history_df.to_csv(history_csv, index=False)

    print("\nTraining completed.")
    print(f"Best model saved at : {best_model_path}")
    print(f"Last model saved at : {last_model_path}")
    print(f"History saved at    : {history_csv}")

    return model, best_model_path, last_model_path, history_df


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    """
    Kode ini mengasumsikan train_loader dan test_loader sudah dibuat sebelumnya.

    Jika Anda punya val_loader, fungsi otomatis bisa menerimanya.
    Contoh:
        model, best_model_path, last_model_path, history_df = train_daml_smp(
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader
        )
    """

    if "train_loader" not in globals() or "test_loader" not in globals():
        raise RuntimeError(
            "train_loader dan test_loader belum ditemukan. "
            "Buat DataLoader terlebih dahulu sebelum menjalankan training."
        )

    model, best_model_path, last_model_path, history_df = train_daml_smp(
        train_loader=train_loader,
        val_loader=globals().get("val_loader", None),
        test_loader=test_loader,
        epochs=150,
        threshold=0.5,
        lr=1e-4,
        weight_decay=1e-5,
        save_dir="comparative_model_6_results",
        model_name="DAML_SMP_model_6",
        use_dice_bce=True
    )


#%%
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
from thop import profile, clever_format

# ============================================================
# SAVE TEST IMAGE RESULTS FOR PYTORCH SEGMENTATION
# ============================================================

def tensor_to_numpy_image(img_tensor, mean=None, std=None):
    """
    Convert tensor image [C,H,W] ke numpy image [H,W,C].
    Jika memakai ImageNet normalization, isi mean dan std.
    """
    img = img_tensor.detach().cpu().float()

    if img.ndim == 4:
        img = img[0]

    # [C,H,W] -> [H,W,C]
    img = img.permute(1, 2, 0).numpy()

    if mean is not None and std is not None:
        mean = np.array(mean).reshape(1, 1, 3)
        std = np.array(std).reshape(1, 1, 3)
        img = img * std + mean

    img = np.clip(img, 0, 1)
    return img


def tensor_to_numpy_mask(mask_tensor):
    """
    Convert mask tensor [1,H,W] atau [H,W] ke numpy [H,W].
    """
    mask = mask_tensor.detach().cpu().float()

    if mask.ndim == 4:
        mask = mask[0]

    if mask.ndim == 3:
        mask = mask.squeeze(0)

    mask = mask.numpy()
    mask = np.clip(mask, 0, 1)
    return mask


def create_overlay_image(image_np, mask_np, alpha=0.45):
    """
    Overlay mask merah di atas original image.
    image_np: [H,W,3], range 0-1
    mask_np : [H,W], range 0/1
    """
    image_np = np.clip(image_np, 0, 1)

    overlay = image_np.copy()
    red_mask = np.zeros_like(image_np)
    red_mask[..., 0] = 1.0

    mask_bool = mask_np > 0.5
    overlay[mask_bool] = (
        (1 - alpha) * image_np[mask_bool] +
        alpha * red_mask[mask_bool]
    )

    overlay = np.clip(overlay, 0, 1)
    return overlay

def normalize_mask_shape(masks, preds):
    """
    Pastikan shape mask sama dengan prediksi.
    Umumnya:
    preds: [B, 1, H, W]
    masks: [B, H, W] atau [B, 1, H, W]
    """
    if masks.ndim == 3:
        masks = masks.unsqueeze(1)

    masks = masks.float()

    if masks.shape[-2:] != preds.shape[-2:]:
        masks = torch.nn.functional.interpolate(
            masks,
            size=preds.shape[-2:],
            mode="nearest"
        )

    return masks

def save_test_image_results_pytorch(
    model,
    data_loader,
    device,
    output_dir,
    threshold=0.5,
    max_save=None,
    model_name="DAML_SMP",
    mean=None,
    std=None
):
    """
    Menyimpan hasil visual test image:
    original, ground truth, prediction, probability map, overlay, comparison.

    Catatan:
    - Model diasumsikan output logits.
    - Karena training memakai BCEWithLogitsLoss, prediksi harus melewati sigmoid.
    """

    model.eval()

    pred_dir = os.path.join(output_dir, "pred_masks")
    gt_dir = os.path.join(output_dir, "gt_masks")
    prob_dir = os.path.join(output_dir, "prob_maps")
    overlay_dir = os.path.join(output_dir, "overlays")
    comparison_dir = os.path.join(output_dir, "comparison")

    for d in [pred_dir, gt_dir, prob_dir, overlay_dir, comparison_dir]:
        os.makedirs(d, exist_ok=True)

    saved_count = 0

    with torch.no_grad():
        for batch_idx, batch in enumerate(data_loader):
            imgs, masks, paths = _unpack_batch(batch)

            imgs = imgs.to(device)
            masks = masks.to(device).float()

            logits = model(imgs)
            masks = normalize_mask_shape(masks, logits)

            probs = torch.sigmoid(logits)
            preds = (probs >= threshold).float()

            batch_size = imgs.size(0)

            for i in range(batch_size):
                if max_save is not None and saved_count >= max_save:
                    print(f"\nSaved {saved_count} test image results to: {output_dir}")
                    return

                img_np = tensor_to_numpy_image(
                    imgs[i],
                    mean=mean,
                    std=std
                )

                gt_np = tensor_to_numpy_mask(masks[i])
                prob_np = tensor_to_numpy_mask(probs[i])
                pred_np = tensor_to_numpy_mask(preds[i])

                if paths is not None:
                    if isinstance(paths, (list, tuple)):
                        base_name = os.path.splitext(os.path.basename(str(paths[i])))[0]
                    else:
                        base_name = f"batch_{batch_idx}_image_{i}"
                else:
                    base_name = f"batch_{batch_idx}_image_{i}"

                # Save GT mask
                gt_save = (gt_np * 255).astype(np.uint8)
                Image.fromarray(gt_save).save(
                    os.path.join(gt_dir, f"{base_name}_gt.png")
                )

                # Save prediction mask
                pred_save = (pred_np * 255).astype(np.uint8)
                Image.fromarray(pred_save).save(
                    os.path.join(pred_dir, f"{base_name}_pred.png")
                )

                # Save probability map
                prob_save = (prob_np * 255).astype(np.uint8)
                Image.fromarray(prob_save).save(
                    os.path.join(prob_dir, f"{base_name}_prob.png")
                )

                # Save overlay
                overlay_np = create_overlay_image(img_np, pred_np, alpha=0.45)
                overlay_save = (overlay_np * 255).astype(np.uint8)
                Image.fromarray(overlay_save).save(
                    os.path.join(overlay_dir, f"{base_name}_overlay.png")
                )

                # Save comparison figure
                plt.figure(figsize=(16, 4))

                plt.subplot(1, 5, 1)
                plt.imshow(img_np)
                plt.title("Original Image")
                plt.axis("off")

                plt.subplot(1, 5, 2)
                plt.imshow(gt_np, cmap="gray")
                plt.title("Ground Truth")
                plt.axis("off")

                plt.subplot(1, 5, 3)
                plt.imshow(prob_np, cmap="gray")
                plt.title("Probability Map")
                plt.axis("off")

                plt.subplot(1, 5, 4)
                plt.imshow(pred_np, cmap="gray")
                plt.title(f"Prediction\nThreshold={threshold}")
                plt.axis("off")

                plt.subplot(1, 5, 5)
                plt.imshow(overlay_np)
                plt.title("Prediction Overlay")
                plt.axis("off")

                plt.suptitle(f"{model_name} - {base_name}", fontsize=14)
                plt.tight_layout()

                comparison_path = os.path.join(
                    comparison_dir,
                    f"{base_name}_comparison.png"
                )

                plt.savefig(comparison_path, dpi=300, bbox_inches="tight")
                plt.close()

                saved_count += 1

    print(f"\nSaved {saved_count} test image results to: {output_dir}")
    
def calculate_flops_pytorch(model, input_size=(3, 224, 224), device="cuda"):
    model.eval()
    model.to(device)

    dummy_input = torch.randn(1, *input_size).to(device)

    macs, params = profile(
        model,
        inputs=(dummy_input,),
        verbose=False
    )

    flops = 2 * macs

    macs_fmt, flops_fmt, params_fmt = clever_format(
        [macs, flops, params],
        "%.4f"
    )

    print("\n================ MODEL COMPLEXITY ================")
    print(f"Input size : {dummy_input.shape}")
    print(f"MACs       : {macs_fmt}")
    print(f"FLOPs      : {flops_fmt}")
    print(f"Params     : {params_fmt}")
    print("==================================================")

    return {
        "macs": macs,
        "flops": flops,
        "params": params,
        "macs_readable": macs_fmt,
        "flops_readable": flops_fmt,
        "params_readable": params_fmt
    }

    
# ============================================================
# FINAL TEST EVALUATION USING BEST MODEL
# ============================================================
save_dir = "comparative_model_6_results"
THRESHOLD=0.5
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
best_model_path = os.path.join(save_dir, "Comparative_model_6_dataset1_new_best.pth")
criterion = nn.BCEWithLogitsLoss()
best_model = DAML_SMP(classes=1).to(device)
best_model.load_state_dict(torch.load(best_model_path, map_location=device))
best_model.eval()

final_summary_csv = os.path.join(
    save_dir,
    "Comparative_model_6_final_test_metrics.csv"
)

final_result, final_per_image_df = evaluate_segmentation_model_pytorch(
    model=best_model,
    data_loader=test_loader,
    criterion=criterion,
    device=device,
    threshold=THRESHOLD,
    save_csv_path=final_summary_csv,
    model_name="DAML_SMP"
)

# ============================================================
# SAVE FINAL TEST IMAGE RESULTS
# ============================================================

test_image_output_dir = os.path.join(
    save_dir,
    "test_images"
)

save_test_image_results_pytorch(
    model=best_model,
    data_loader=test_loader,
    device=device,
    output_dir=test_image_output_dir,
    threshold=THRESHOLD,
    max_save=None,
    model_name="DAML_SMP",
    mean=None,
    std=None
)

complexity = calculate_flops_pytorch(
    model=best_model,
    input_size=(3, 224, 224),
    device=device
)

flops_csv = os.path.join(save_dir, "Comparative_model_6_flops_params.csv")

pd.DataFrame([{
    "model": "DAML_SMP",
    "input_size": "3x224x224",
    "macs": complexity["macs"],
    "flops": complexity["flops"],
    "params": complexity["params"],
    "macs_readable": complexity["macs_readable"],
    "flops_readable": complexity["flops_readable"],
    "params_readable": complexity["params_readable"]
}]).to_csv(flops_csv, index=False)

print(f"FLOPs and params saved to: {flops_csv}")

print("\n================ FINAL TEST SUMMARY ================")
print(final_result)
print(f"\nTest image results saved at: {test_image_output_dir}")