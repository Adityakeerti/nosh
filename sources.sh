#!/usr/bin/env bash
set -euo pipefail
mkdir -p data weights
curl -fL --retry 2 'https://drive.google.com/uc?export=download&id=1_2_S2x3kiZKvrA0mOVVsSJ1OSJrVvY5m' -o data/assignment.pdf
python - <<'PY'
from pypdf import PdfReader
for page in PdfReader('data/assignment.pdf').pages:
    for ref in page.get('/Annots', []):
        uri = ref.get_object().get('/A', {}).get('/URI')
        if uri:
            print(uri)
PY
curl -fL --retry 2 'https://drive.google.com/uc?export=download&id=1a58rACcCFnaj0ZiDoNyGbDWXunRyWziv' -o data/eggs.zip
echo 'c2c2aca6407a72b065f0dff0b801c352acdb50eb843915396237cafcf8d7485a  data/eggs.zip' | sha256sum -c
unzip -oq data/eggs.zip -d data/eggs
curl -fL --retry 2 'https://github.com/ultralytics/assets/releases/download/v8.3.0/sam2.1_t.pt' -o weights/sam2.1_t.pt
echo '3c1e81ca9b037dd39d70a014ddb9a813d6c4c4e12555420db7eaff31689bd4e3  weights/sam2.1_t.pt' | sha256sum -c
