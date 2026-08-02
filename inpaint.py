## this is an example code , feel free to edit it
import argparse
import os

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO

# Manga/anime fine-tuned LaMa checkpoint (jit-traced), trained on ~300k manga/anime
# images - produces much cleaner results on screentones/line art than generic big-lama.
# Source: https://github.com/Sanster/models/releases/tag/AnimeMangaInpainting
ANIME_LAMA_URL = "https://github.com/Sanster/models/releases/download/AnimeMangaInpainting/anime-manga-big-lama.pt"


def get_lama(device="cpu"):
    cache_dir = os.path.join(torch.hub.get_dir(), "checkpoints")
    os.makedirs(cache_dir, exist_ok=True)
    model_path = os.path.join(cache_dir, "anime-manga-big-lama.pt")
    if not os.path.exists(model_path):
        print("Downloading manga/anime fine-tuned LaMa checkpoint (~200MB)...")
        torch.hub.download_url_to_file(ANIME_LAMA_URL, model_path)

    os.environ["LAMA_MODEL"] = model_path
    from simple_lama_inpainting import SimpleLama

    return SimpleLama(device=torch.device(device))


def build_mask(shape, result, class_ids, padding):
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    kernel = None
    if padding > 0:
        kernel = np.ones((padding * 2 + 1, padding * 2 + 1), dtype=np.uint8)

    if result.masks is not None:
        for polygon, cls in zip(result.masks.xy, result.boxes.cls):
            if int(cls) not in class_ids:
                continue
            points = polygon.astype(np.int32)
            if len(points) >= 3:
                cv2.fillPoly(mask, [points], 255)
    else:
        # fall back to boxes if the model has no segmentation head
        for box, cls in zip(result.boxes.xyxy, result.boxes.cls):
            if int(cls) not in class_ids:
                continue
            x1, y1, x2, y2 = box.tolist()
            cv2.rectangle(mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, -1)

    if kernel is not None:
        mask = cv2.dilate(mask, kernel)

    return mask


def clean_image(lama, result, class_ids, padding):
    image_bgr = cv2.imread(result.path)
    mask = build_mask(image_bgr.shape, result, class_ids, padding)

    if not mask.any():
        return image_bgr, mask

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    cleaned_pil = lama(Image.fromarray(image_rgb), Image.fromarray(mask))
    cleaned_bgr = cv2.cvtColor(np.array(cleaned_pil), cv2.COLOR_RGB2BGR)
    return cleaned_bgr, mask


def main():
    parser = argparse.ArgumentParser(description="Manga Text Removal via YOLO Segmentation + LaMa Inpainting")
    parser.add_argument("--source", type=str, required=True, help="Path to input manga image or directory")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--classes", type=str, default="text", help="Comma-separated class names to remove (e.g. text,sfx)")
    parser.add_argument("--padding", type=int, default=3, help="Pixels to grow each mask by (dilation) before inpainting")
    parser.add_argument("--out", type=str, default="runs/inpaint", help="Output directory for cleaned images")
    parser.add_argument("--save-mask", action="store_true", help="Also save the mask used for inpainting")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device to run YOLO and LaMa on")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    model = YOLO("best.pt")
    name_to_id = {name: idx for idx, name in model.names.items()}
    requested = [c.strip() for c in args.classes.split(",") if c.strip()]
    class_ids = {name_to_id[name] for name in requested if name in name_to_id}
    if not class_ids:
        raise ValueError(f"None of the requested classes {requested} exist in model classes {list(name_to_id)}")

    results = model.predict(source=args.source, conf=args.conf, device=args.device, save=False)

    lama = get_lama(args.device)

    for result in results:
        cleaned, mask = clean_image(lama, result, class_ids, args.padding)

        stem = os.path.splitext(os.path.basename(result.path))[0]
        out_path = os.path.join(args.out, f"{stem}_clean.png")
        cv2.imwrite(out_path, cleaned)

        if args.save_mask:
            mask_path = os.path.join(args.out, f"{stem}_mask.png")
            cv2.imwrite(mask_path, mask)

    print(f"Text removal completed! Check '{args.out}' for results.")


if __name__ == "__main__":
    main()
