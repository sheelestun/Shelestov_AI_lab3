from pathlib import Path
import yaml


def validate_dataset(dataset_dir: str) -> Path:
    base = Path(dataset_dir).resolve()
    yaml_path = base / "data.yaml"

    if not yaml_path.exists():
        raise FileNotFoundError(f"Не найден {yaml_path}")

    with open(yaml_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for key in ['train', 'val', 'test']:
        if key in cfg:
            list_path = Path(cfg[key])
            if not list_path.exists():
                raise FileNotFoundError(f"Не найден список {key}: {list_path}")
            if list_path.stat().st_size == 0:
                raise ValueError(f"Пустой файл списка: {list_path}")

    print(f"Датасет проверен: {base}")
    return yaml_path