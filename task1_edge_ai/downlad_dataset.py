# download_dataset.py
import os
import urllib.request
import zipfile

URL = "https://github.com/garythung/trashnet/raw/master/data/dataset-resized.zip"
ZIP = "data.zip"
EXTRACT = "data/raw"

os.makedirs(EXTRACT, exist_ok=True)
print("Downloading dataset...")
urllib.request.urlretrieve(URL, ZIP)
print("Extracting...")
with zipfile.ZipFile(ZIP, 'r') as f:
    f.extractall(EXTRACT)
os.remove(ZIP)
print("Done! 6 classes in data/raw")