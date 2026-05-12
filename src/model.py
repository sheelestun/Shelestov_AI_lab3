import torch

from pathlib import Path
from ultralytics import YOLO
from utils import save_metrics


class AirplaneDetector:
    def __init__(self, pretrained_weights: str = "yolov8n.pt"):
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

        self.model = YOLO(pretrained_weights)

    def train(self, data_yaml: str, epochs: int = 50, imgsz: int = 640,
              batch: int = 16, project: str = "artifacts", name: str = "hrplanes_v1"):

        print(f"Обучение: {name}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")

        results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            project=project,
            name=name,
            exist_ok=True,
            patience=15,
            save=True,
            plots=True,
            device="cuda:0",
            amp=True,  # Mixed Precision
            workers=0,
            cache=False,
            optimizer="auto",
            close_mosaic=10,  # отключить mosaic на последних эпохах
            verbose=False
        )

        run_dir = Path(project) / name
        save_metrics(results, run_dir)
        print(f"Обучение завершено. Артефакты: {run_dir}")
        return run_dir

    def validate(self, weights_path: str, data_yaml: str, imgsz: int = 640):
        model = YOLO(weights_path)
        return model.val(
            data=data_yaml,
            imgsz=imgsz,
            device="cuda:0",
            amp=True,
            workers=0
        )

    def test(self, weights_path: str, data_yaml: str, imgsz: int = 640,
             save_dir: str = "artifacts/test_results"):
        model = YOLO(weights_path)
        return model.val(
            data=data_yaml,
            imgsz=imgsz,
            save=True,
            save_json=True,
            device="cuda:0",
            amp=True,
            project=save_dir,
            workers=0
        )