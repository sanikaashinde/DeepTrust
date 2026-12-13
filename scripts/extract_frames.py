import argparse, cv2
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description='Extract frames from videos organized in real/fake folders.')
 p.add_argument('--input',default='data/raw/videos'); p.add_argument('--output',default='data/raw/images'); p.add_argument('--every',type=int,default=2); p.add_argument('--max-frames',type=int,default=100)
 a=p.parse_args(); src=Path(a.input); out=Path(a.output)
 if a.every<1: raise SystemExit('--every must be >=1')
 for label in ['real','fake']:
  folder=src/label
  if not folder.exists(): print('Skipping missing folder',folder); continue
  for video in folder.glob('*'):
   cap=cv2.VideoCapture(str(video))
   if not cap.isOpened(): print('Cannot open',video); continue
   count=0; frame_id=0; dest=out/label/video.stem; dest.mkdir(parents=True,exist_ok=True)
   while count<a.max_frames:
    ok,frame=cap.read()
    if not ok: break
    if frame_id%a.every==0:
     cv2.imwrite(str(dest/f'frame_{frame_id:06d}.jpg'),frame); count+=1
    frame_id+=1
   cap.release(); print(video.name,'->',count,'frames')
if __name__=='__main__': main()
