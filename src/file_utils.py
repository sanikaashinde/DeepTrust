
from pathlib import Path
import json
import pandas as pd

def ensure_directory(path):
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory

def file_exists(path):
    return Path(path).is_file()

def save_json(data, path):
    path = Path(path)
    ensure_directory(path.parent)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)

    return path

def load_json(path):
    path = Path(path)

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)

def save_dataframe(dataframe, path):
    path = Path(path)
    ensure_directory(path.parent)
    dataframe.to_csv(path, index=False)
    return path

def load_dataframe(path):
    return pd.read_csv(path)
