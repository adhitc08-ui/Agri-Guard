"""Bundle only runtime code and model artifacts. Run from the project root."""
import sys
from zipfile import ZipFile, ZIP_DEFLATED
from pathlib import Path

files = ["backend/main.py", "backend/history.py", "backend/requirements.txt",
         "backend/.env.example", "README.md",
         "ML/dataset/models/experimental_v1/best.pt",
         "ML/dataset/models/experimental_v1/model_metadata.json",
         "ML/pest/models/best.pt", "ML/pest/models/inference_config.json"]
if __name__=="__main__":
    if len(sys.argv)!=2 or Path(sys.argv[1]).suffix!=".zip":
        raise SystemExit("Specify a new .zip destination")
    with ZipFile(sys.argv[1],"x",compression=ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file)
