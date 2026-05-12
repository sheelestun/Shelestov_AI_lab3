import os
import yaml
from pathlib import Path


DATASET_ROOT = Path("C:/Python/Introduction_for_AI/labs/Detection/data/HRPlanes")
IMG_DIR = DATASET_ROOT / "img"

def fix_txt_file(input_txt: str, output_txt: str):
    with open(input_txt, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    corrected = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        filename = os.path.basename(line)
        full_path = IMG_DIR / filename

        if full_path.exists():
            corrected.append(str(full_path).replace("\\", "/"))

    with open(output_txt, 'w', encoding='utf-8') as f:
        f.write('\n'.join(corrected))

    return len(corrected)


def create_yaml():
    stats = {}
    for split, infile, outfile in [
        ('train', 'train.txt', 'train_fixed.txt'),
        ('val', 'validation.txt', 'val_fixed.txt'),
        ('test', 'test.txt', 'test_fixed.txt')
    ]:
        count = fix_txt_file(DATASET_ROOT / infile, DATASET_ROOT / outfile)
        stats[split] = count
        print(f"{split}: {count} файлов")
    yaml_content = {
        'train': str((DATASET_ROOT / 'train_fixed.txt').resolve()).replace("\\", "/"),
        'val': str((DATASET_ROOT / 'val_fixed.txt').resolve()).replace("\\", "/"),
        'test': str((DATASET_ROOT / 'test_fixed.txt').resolve()).replace("\\", "/"),
        'nc': 1,
        'names': {0: 'airplane'}
    }

    yaml_path = DATASET_ROOT / "data.yaml"
    with open(yaml_path, 'w', encoding='utf-8') as f:
        yaml.dump(yaml_content, f, default_flow_style=False, sort_keys=False)

    print(f"\nСоздан {yaml_path}")
    return yaml_path


if __name__ == "__main__":
    create_yaml()