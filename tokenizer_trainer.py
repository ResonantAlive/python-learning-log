import json
from pathlib import Path


root = Path(r"D:\Project-With-GIt\Learning\dataset\train_data")

fineweb_paths = sorted(root.glob("FineWeb-edu/*.jsonl"))
cci_paths = sorted(root.glob("CCI/*.jsonl"))            #两个变量类型均为列表，文件路径的列表，sorted方法为排序整理作用为列表

damaged = root / "CCI" / "part-00000-6f0afd98-d375-4d7f-8299-ac5e070bf4fc-c000.jsonl"
if damaged in cci_paths:
    cci_paths.remove(damaged)

paths = fineweb_paths + cci_paths

def iter_texts(paths):
    for path in paths:
        with path.open(encoding = "utf-8-sig") as file:
            for line in file:
                if not line.strip():
                    continue

                record = json.loads(line)
                text = record.get("text") or record.get("content")
                if isinstance(text, str) and text.strip():
                    yield text


for path in paths:
    text = next(iter_texts([path]), "")
    print(path.name, repr(text[:80]))