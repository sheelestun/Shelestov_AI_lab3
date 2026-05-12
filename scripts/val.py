import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.model import AirplaneDetector
from src.utils import save_metrics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="artifacts/hrplanes_v1/weights/best.pt")
    parser.add_argument("--data", type=str, default="C:/Python/Introduction_for_AI/labs/Detection/data/HRPlanes/data.yaml")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    detector = AirplaneDetector()
    results = detector.validate(args.weights, args.data, args.imgsz)
    save_metrics(results, Path("artifacts/val_metrics"))
    print(results)

if __name__ == "__main__":
    main()