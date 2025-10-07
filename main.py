import os, shutil
from ultralytics import YOLO
import cv2

MODEL_PATH = "yolov8n.pt"
INPUT_FOLDER = "input_images"
OUTPUT_FOLDER = "output"

def detect_objects():
    # Membuka model YOLO
    model = YOLO(MODEL_PATH)

    # Membuat folder output baru
    os.makedirs(OUTPUT_FOLDER)

    # Proses semua gambar di folder input
    for image_name in os.listdir(INPUT_FOLDER):
        input_path = os.path.join(INPUT_FOLDER, image_name)
        output_path = os.path.join(OUTPUT_FOLDER, image_name)

        if not input_path.lower().endswith(('.png', '.jpg', '.jpeg')):
            continue

        # Deteksi objek pada gambar
        results = model.predict(input_path, conf=0.5, save=False)

        # Simpan gambar hasil deteksi ke folder output
        for result in results:
            annotated_image = result.plot(result)  # Gambar kotak deteksi di gambar
            cv2.imwrite(output_path, annotated_image)  # Simpan gambar ke output
            print(f"Hasil deteksi disimpan ke: {image_name}")

if __name__ == "__main__":
    detect_objects()