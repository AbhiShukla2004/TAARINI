from fastapi import APIRouter, UploadFile, File
from fastapi.responses import JSONResponse
from ultralytics import YOLO
from PIL import Image
import torch
import os
import cv2
import numpy as np
from models.unet import UNet
from torchvision import transforms
import uuid

router = APIRouter()

# Load YOLOv8 model
yolo_model = YOLO('weights/best.pt')

# Load U-Net model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
unet_model = UNet(in_channels=3, num_classes=1).to(device)
unet_model.load_state_dict(torch.load('weights/unet.pth', map_location=device))
unet_model.eval()

transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor()
])

SAVE_DIR = "static/uploads"
os.makedirs(SAVE_DIR, exist_ok=True)


@router.post("/detect")
async def detect(image: UploadFile = File(...)):
    try:
        # Save input image temporarily
        img_bytes = await image.read()
        file_name = f"{uuid.uuid4().hex}.jpg"
        input_path = os.path.join(SAVE_DIR, file_name)
        with open(input_path, "wb") as f:
            f.write(img_bytes)

        pil_img = Image.open(input_path).convert("RGB")

        # Run YOLOv8
        yolo_result = yolo_model(input_path)[0]
        yolo_img_path = os.path.join(SAVE_DIR, f"yolo_{file_name}")
        yolo_result.save(save_dir=SAVE_DIR)

        # Run U-Net
        input_tensor = transform(pil_img).unsqueeze(0).to(device)
        with torch.no_grad():
            pred_mask = unet_model(input_tensor)
            pred_mask = torch.sigmoid(pred_mask)
            pred_mask = (pred_mask > 0.5).float()

        # Convert mask to image
        mask_np = pred_mask.squeeze().cpu().numpy() * 255
        mask_img = Image.fromarray(mask_np.astype(np.uint8)).convert("L")
        unet_img_path = os.path.join(SAVE_DIR, f"unet_{file_name}")
        mask_img.save(unet_img_path)

        return JSONResponse(content={
            "original": f"/{input_path}",
            "yolo_output": f"/{yolo_img_path}",
            "unet_output": f"/{unet_img_path}"
        })

    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
