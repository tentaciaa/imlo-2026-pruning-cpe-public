"""Illustrative manual train subject/head ROIs; no detector or accuracy claim."""
import json,csv
from pathlib import Path
from PIL import Image,ImageDraw
out=Path('results/iwildcam_hardware/input'); candidates=json.loads((out/'visual_candidates.json').read_text()); cases=[(2,(150/796,143/448,310/796,312/448),(151/796,144/448,173/796,178/448)),(14,(460/796,191/448,670/796,371/448),(633/796,194/448,674/796,238/448)),(22,(310/598,178/448,494/598,327/448),(309/598,240/448,344/598,266/448))];rows=[];canvas=Image.new('RGB',(1450,3*390),'white');draw=ImageDraw.Draw(canvas);ann=[]
for k,(idx,body,head) in enumerate(cases):
 r=candidates[idx];assert r['split']=='train';im=Image.open(Path('data/iwildcam-wilds-v2/train')/r['filename']).convert('RGB');ann.append({'candidate_index':idx,'filename':r['filename'],'global_row':r[''],'split':'train','original_width':im.width,'original_height':im.height,'body_roi_normalized_xyxy':body,'head_roi_normalized_xyxy':head,'annotation':'manual approximate visible subject/head, illustrative, not ground truth'})
 original=im.copy();original.thumbnail((430,330));canvas.paste(original,(0,k*390+30));draw.text((0,k*390),f'Train example {idx}; yellow=subject, red=head',fill='black')
 for b,color in [(body,'#ffff00'),(head,'#ff0000')]:draw.rectangle((b[0]*original.width,k*390+30+b[1]*original.height,b[2]*original.width,k*390+30+b[3]*original.height),outline=color,width=2)
 for j,res in enumerate([96,128,160,224]):
  tiny=im.resize((res,res),Image.Resampling.BILINEAR);shown=tiny.resize((224,224),Image.Resampling.NEAREST);x=470+j*240;y=k*390+30;canvas.paste(shown,(x,y));draw.text((x,k*390),f'{res}x{res} (display 224)',fill='black')
  for name,b in [('body',body),('head',head)]:
   w=(b[2]-b[0])*res;h=(b[3]-b[1])*res;rows.append({'filename':r['filename'],'candidate_index':idx,'resolution':res,'roi':name,'width_pixels':w,'height_pixels':h,'rectangle_area_pixels':w*h,'frame_area_fraction':(b[2]-b[0])*(b[3]-b[1])});draw.text((x,y+240+(name=='head')*16),f'{name}: {w:.1f} x {h:.1f}px',fill='black')
canvas.save(out/'resolution_roi_plate.png');(out/'manual_roi_annotations.json').write_text(json.dumps(ann,indent=2));
with (out/'roi_projected_pixels.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
# Draw crop parameters only; no model or image content selection.
import torch
from torchvision.transforms import RandomResizedCrop
torch.manual_seed(1984);crop_rows=[]
for r in ann:
 im=Image.open(Path('data/iwildcam-wilds-v2/train')/r['filename']);values=[]
 for _ in range(256):
  top,left,h,w=RandomResizedCrop.get_params(im,(.08,1.),(.75,4/3));overlaps={}
  for name in ['body','head']:
   x1,y1,x2,y2=r[name+'_roi_normalized_xyxy'];x1*=im.width;x2*=im.width;y1*=im.height;y2*=im.height
   overlaps[name]=max(0,min(x2,left+w)-max(x1,left))*max(0,min(y2,top+h)-max(y1,top))/((x2-x1)*(y2-y1))
  values.append(overlaps)
 crop_rows.append({'filename':r['filename'],'draws':256,'body_zero_overlap_fraction':sum(v['body']==0 for v in values)/256,'head_zero_overlap_fraction':sum(v['head']==0 for v in values)/256,'body_fully_retained_fraction':sum(v['body']>.999999 for v in values)/256})
(out/'crop_roi_simulation.json').write_text(json.dumps({'seed':1984,'scale':[.08,1.],'ratio':[.75,4/3],'notes':'Default training RandomResizedCrop params only; geometric overlap of approximate illustrative boxes, no model and no accuracy inference.','rows':crop_rows},indent=2))
