import argparse
from pathlib import Path
from PIL import Image
EXT={'.jpg','.jpeg','.png','.webp','.bmp'}
def main():
 p=argparse.ArgumentParser(); p.add_argument('--root',default='data/raw/images'); args=p.parse_args(); root=Path(args.root)
 if not root.exists(): raise SystemExit(f'Dataset root missing: {root}')
 total=0
 for split in ['train','val','test']:
  print('\n',split); s=root/split
  if not s.exists(): print('MISSING split folder'); continue
  for cls in ['real','fake']:
   folder=s/cls; files=[f for f in folder.rglob('*') if f.suffix.lower() in EXT] if folder.exists() else []
   bad=0
   for f in files:
    try:
     with Image.open(f) as im: im.verify()
    except Exception: bad+=1
   print(f'{cls}: {len(files)} images; invalid={bad}'); total+=len(files)
 print('\nTotal image files:',total)
if __name__=='__main__': main()
