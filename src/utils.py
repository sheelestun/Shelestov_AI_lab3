import json
from pathlib import Path


def save_metrics(results_obj, save_dir: Path, filename: str = "metrics.json"):
    metrics = {}
    if hasattr(results_obj, "box"):
        try:
            metrics["mAP50"] = float(results_obj.box.map50)
            metrics["mAP50-95"] = float(results_obj.box.map)
        except AttributeError:
            metrics["mAP50"] = 0.0
            metrics["mAP50-95"] = 0.0
        if hasattr(results_obj, "speed"):
            metrics.update({k: float(v) for k, v in results_obj.speed.items()})
    save_dir.mkdir(parents=True, exist_ok=True)
    out_path = save_dir / filename

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    m50 = metrics.get('mAP50', 0)
    m95 = metrics.get('mAP50-95', 0)
    print(f"Метрики сохранены: {out_path}")
    print(f"mAP50: {m50:.4f} | mAP50-95: {m95:.4f}")

    return metrics