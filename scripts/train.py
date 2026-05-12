import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model import AirplaneDetector
from src.data import validate_dataset
from src.prepare_data import create_yaml

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--project", type=str, default="artifacts")
    parser.add_argument("--name", type=str, default="hrplanes_v1")
    args = parser.parse_args()

    dataset_path = "C:/Python/Introduction_for_AI/labs/Detection/data/HRPlanes"
    data_yaml = create_yaml()
    validate_dataset(dataset_path)

    detector = AirplaneDetector(pretrained_weights=args.weights)
    detector.train(
        data_yaml=str(data_yaml),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        project=args.project,
        name=args.name
    )


if __name__ == "__main__":
    main()