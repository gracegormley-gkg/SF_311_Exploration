"""Download encampment report photos, resized for CLIP / ResNet."""
import csv
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from io import BytesIO
from pathlib import Path

import pandas as pd
import requests
from PIL import Image, ImageOps
from tqdm import tqdm

PROJECT = Path(__file__).parent
OUT_DIR = PROJECT / 'photos'
LOG_FILE = PROJECT / 'photo_download_log.csv'
SHORT_SIDE = 256          # CLIP/ResNet crop to 224, so 256 leaves a margin
WORKERS = 16
SAMPLE = None

OUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(PROJECT / '"Encampment".csv',
                 usecols=['service_request_id', 'media_url'],
                 dtype={'service_request_id': str})
df = df.dropna(subset=['media_url'])
# Verint links return an HTML page, not an image; skip them
df = df[~df['media_url'].str.contains('verintcloudservices', na=False)]
if SAMPLE:
    df = df.sample(SAMPLE, random_state=0)

# resumable: skip photos already on disk
done = {p.stem for p in OUT_DIR.glob('*.jpg')}
todo = df[~df['service_request_id'].isin(done)]
print(f'{len(df):,} photo links, {len(done):,} already downloaded, {len(todo):,} to go')

local = threading.local()
def session():
    if not hasattr(local, 's'):
        local.s = requests.Session()
        local.s.headers['User-Agent'] = 'STAT362-class-project'
    return local.s

def fetch(req_id, url):
    try:
        r = session().get(url, timeout=15)
        ctype = r.headers.get('Content-Type', '')
        if not r.ok:
            return req_id, url, f'http_{r.status_code}'
        if not ctype.startswith('image/'):
            return req_id, url, f'not_image:{ctype.split(";")[0]}'
        img = Image.open(BytesIO(r.content))
        img = ImageOps.exif_transpose(img).convert('RGB')   # fix phone rotation
        scale = SHORT_SIDE / min(img.size)
        if scale < 1:
            img = img.resize((round(img.width * scale), round(img.height * scale)),
                             Image.LANCZOS)
        img.save(OUT_DIR / f'{req_id}.jpg', quality=90)
        return req_id, url, 'ok'
    except Exception as e:
        return req_id, url, f'error:{type(e).__name__}'

new_log = not LOG_FILE.exists()
with open(LOG_FILE, 'a', newline='') as fh, ThreadPoolExecutor(WORKERS) as ex:
    writer = csv.writer(fh)
    if new_log:
        writer.writerow(['service_request_id', 'media_url', 'status'])
    futures = [ex.submit(fetch, rid, url)
               for rid, url in zip(todo['service_request_id'], todo['media_url'])]
    for f in tqdm(as_completed(futures), total=len(futures)):
        writer.writerow(f.result())

log = pd.read_csv(LOG_FILE)
print(log['status'].str.split(':').str[0].value_counts())
