"""Train-only bounded CPU JPEG stages, warm-cache timings, no model or evaluation."""
import csv,io,json,random,statistics,time,sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from PIL import Image
from src.data.iwildcam import IWildCamDataset
from src.data.loading import build_transforms,IndexedDataset,LoaderConfig,make_loader

def main():
 p=argparse.ArgumentParser();p.add_argument('--resolutions',default='96,128,160,224');p.add_argument('--count',type=int,default=32);a=p.parse_args();torch.set_num_threads(1)
 root=Path('data/iwildcam-wilds-v2');out=Path('results/iwildcam_hardware/input');out.mkdir(parents=True,exist_ok=True)
 ds=IWildCamDataset(root,'train');ix=random.Random(1984).sample(range(len(ds)),a.count); all_records=ds.records(); records=[all_records[i] for i in ix]; paths=[root/'train'/ds.rows[i][1] for i in ix];blobs=[p.read_bytes() for p in paths];ims=[]
 for b in blobs:
  with Image.open(io.BytesIO(b)) as im:ims.append(im.convert('RGB'))
 report={'config':{'split':'train','seed':1984,'sample_count':a.count,'warmup':1,'repeats':3,'torch_threads':1,'batch_size':16,'cache':'warm/reused OS cache; no cold-cache claim','resolutions':a.resolutions,'test_images_opened':False},'samples':[{'filename':ds.rows[i][1],'global_row':ds.rows[i][0],'size':im.size,'jpeg_bytes':len(b)} for i,im,b in zip(ix,ims,blobs)],'rows':[]}
 def measure(stage,fn,**kw):
  vals=[]
  for rep in range(4):
   random.seed(1984+rep);torch.manual_seed(1984+rep);t=time.perf_counter();fn();dt=time.perf_counter()-t
   if rep:vals.append(dt)
  row=dict(stage=stage,seconds=vals,median_seconds=statistics.median(vals),images_per_second=a.count/statistics.median(vals),**kw);report['rows'].append(row);print(stage,kw,round(row['images_per_second'],1),flush=True);(out/'measurements.json').write_text(json.dumps(report,indent=2))
 measure('jpeg_file_read',lambda:[p.read_bytes() for p in paths])
 def decode():
  for b in blobs:
   with Image.open(io.BytesIO(b)) as im:im.convert('RGB')
 measure('jpeg_decode_rgb',decode)
 for res in map(int,a.resolutions.split(',')):
  measure('bilinear_square_resize',lambda:[im.resize((res,res),Image.Resampling.BILINEAR) for im in ims],resolution=res)
  for aug in [False,True]:
   tf=build_transforms('iwildcam',resolution=res,training=aug)
   measure('in_memory_transform',lambda:[tf(im) for im in ims],resolution=res,augmentation=aug)
   data=IndexedDataset(ds,records,transform=tf)
   for workers in [0]:
    loader=make_loader(data,LoaderConfig(batch_size=16,num_workers=workers,shuffle=False,persistent_workers=workers>0))
    measure('real_jpeg_dataloader',lambda:list(loader),resolution=res,augmentation=aug,num_workers=workers,persistent_workers=workers>0,prefetch_factor=2)
    del loader
 (out/'config.json').write_text(json.dumps(report['config'],indent=2))
if __name__=='__main__':main()
