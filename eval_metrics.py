import argparse
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from unet import UNet
from evaluate import evaluate
from utils.data_loading import BasicDataset, CarvanaDataset
from utils.dice_score import dice_loss


def compute_metrics(model, dataloader, device, amp=False, n_classes=2):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_pixels = 0

    fg_intersection = 0
    fg_union = 0
    fg_pred_sum = 0
    fg_true_sum = 0

    criterion = nn.CrossEntropyLoss() if n_classes > 1 else nn.BCEWithLogitsLoss()

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating", unit="batch"):
            images = batch["image"].to(device=device, dtype=torch.float32)
            true_masks = batch["mask"].to(device=device, dtype=torch.long)

            with torch.autocast(device.type if device.type != "mps" else "cpu", enabled=amp):
                logits = model(images)

                if n_classes == 1:
                    loss = criterion(logits.squeeze(1), true_masks.float())
                    probs = torch.sigmoid(logits.squeeze(1))
                    pred_masks = (probs > 0.5).long()

                    loss += dice_loss(
                        probs,
                        true_masks.float(),
                        multiclass=False
                    )

                else:
                    loss = criterion(logits, true_masks)
                    pred_masks = logits.argmax(dim=1)

                    loss += dice_loss(
                        F.softmax(logits, dim=1).float(),
                        F.one_hot(true_masks, n_classes).permute(0, 3, 1, 2).float(),
                        multiclass=True
                    )

            total_loss += loss.item()

            total_correct += (pred_masks == true_masks).sum().item()
            total_pixels += true_masks.numel()

            # foreground class = 1
            pred_fg = pred_masks == 1
            true_fg = true_masks == 1

            intersection = (pred_fg & true_fg).sum().item()
            union = (pred_fg | true_fg).sum().item()

            fg_intersection += intersection
            fg_union += union
            fg_pred_sum += pred_fg.sum().item()
            fg_true_sum += true_fg.sum().item()

    avg_loss = total_loss / max(len(dataloader), 1)

    pixel_acc = total_correct / max(total_pixels, 1)

    dice = (2 * fg_intersection) / max(fg_pred_sum + fg_true_sum, 1)

    iou = fg_intersection / max(fg_union, 1)

    return {
        "Validation Loss": avg_loss,
        "Foreground Dice": dice,
        "Foreground IoU": iou,
        "Pixel Accuracy": pixel_acc
    }


def get_args():
    parser = argparse.ArgumentParser(description="Evaluate U-Net segmentation metrics")

    parser.add_argument("--model", type=str, required=True, help="Path to .pth model")
    parser.add_argument("--scale", type=float, default=0.25, help="Image scale")
    parser.add_argument("--validation", type=float, default=20.0, help="Validation percent")
    parser.add_argument("--classes", type=int, default=2, help="Number of classes")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size")
    parser.add_argument("--amp", action="store_true", help="Use AMP mixed precision")

    return parser.parse_args()


if __name__ == "__main__":
    args = get_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    dir_img = Path("./data/imgs/")
    dir_mask = Path("./data/masks/")

    try:
        dataset = CarvanaDataset(dir_img, dir_mask, args.scale)
    except (AssertionError, RuntimeError, IndexError):
        dataset = BasicDataset(dir_img, dir_mask, args.scale)

    n_val = int(len(dataset) * args.validation / 100)
    n_train = len(dataset) - n_val

    _, val_set = random_split(
        dataset,
        [n_train, n_val],
        generator=torch.Generator().manual_seed(0)
    )

    val_loader = DataLoader(
        val_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    model = UNet(n_channels=3, n_classes=args.classes, bilinear=False)
    model = model.to(device=device)

    state_dict = torch.load(args.model, map_location=device)
    state_dict.pop("mask_values", None)
    model.load_state_dict(state_dict)

    metrics = compute_metrics(
        model=model,
        dataloader=val_loader,
        device=device,
        amp=args.amp,
        n_classes=args.classes
    )

    print("\nEvaluation Results")
    print("------------------")
    for k, v in metrics.items():
        print(f"{k}: {v:.6f}")

    Path("logs").mkdir(exist_ok=True)
    output_path = Path("logs/eval_metrics.txt")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("Evaluation Results\n")
        f.write("------------------\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v:.6f}\n")

    print(f"\nSaved metrics to: {output_path}")