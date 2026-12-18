"""Public FlyWire connectivity and annotation tables. No project data is sent."""
import urllib.request as url
from pathlib import Path
import json,hashlib,time,os
root=Path(__file__).absolute().parent/'raw'
revision='a83b2776d60d5764cef36b927f5f9679c16c47a2'
afile='supplemental_files/Supplemental_file1_neuron_annotations.tsv'
repo='flyconnectome/flywire_annotations'
def readjson(path):
 with url.urlopen(path,timeout=40) as f:return json.load(f)
def hashfile(path,algo):
 h=hashlib.new(algo)
 if algo=='sha1':h.update(('blob %d\0'%path.stat().st_size).encode())
 with path.open('rb') as fp:
  while b:=fp.read(2**20):h.update(b)
 return h.hexdigest()
def retrieve(link,name,size,algo,digest):
 path=root/name;tmp=path.with_suffix(path.suffix+'.part')
 if not path.exists():
  for attempt in range(5):
   n=tmp.stat().st_size if tmp.exists() else 0
   if n==size:break
   head={'User-Agent':'FirstLight-FlyWire/1.0 (private research)'}
   if n:head['Range']='bytes=%d-'%n
   try:
    with url.urlopen(url.Request(link,headers=head),timeout=65)as response:
     if n and response.status!=206:n=0
     if response.status==206:assert response.headers['Content-Range'].startswith('bytes %d-'%n)
     assert response.status in (200,206)
     with tmp.open('ab' if n else 'wb')as fp:
      while b:=response.read(1024**2):
       fp.write(b);n+=len(b)
       if n%(64*1024**2)<len(b):print(name,n,'of',size,flush=True)
       if n>size:raise ValueError('Unexpected file size')
     if n==size:break
   except OSError as e:print('network',attempt,str(e),flush=True)
  assert tmp.stat().st_size==size and hashfile(tmp,algo)==digest,name
  tmp.replace(path)
 assert path.stat().st_size==size and hashfile(path,algo)==digest
 out=dict(url=link,name=name,bytes=size,upstream_digest=algo+':'+digest,sha256=hashfile(path,'sha256'))
 print('VERIFIED',out,flush=True);return out
def main():
 root.mkdir(parents=True,exist_ok=True);inventory=[]
 archive=readjson('https://zenodo.org/api/records/10676866')
 meta=readjson('https://api.github.com/repos/'+repo+'/git/trees/'+revision+'?recursive=1')
 a=next(x for x in meta['tree']if x['path']==afile)
 inventory.append(retrieve('https://raw.githubusercontent.com/'+repo+'/'+revision+'/'+afile,'annotations.tsv',a['size'],'sha1',a['sha']))
 expect={'proofread_root_ids_783.npy':'e0e6c19732fd8c7a4e39a2d170105421','proofread_connections_783.feather':'f48f972d262323a102aed49af1396b8a'}
 for key,checksum in expect.items():
  f=next(x for x in archive['files']if x['key']==key)
  assert f['checksum']=='md5:'+checksum
  inventory.append(retrieve('https://zenodo.org/records/10676866/files/'+key+'?download=1',key,f['size'],'md5',checksum))
 (root.parent/'sources.json').write_text(json.dumps(dict(dataset='FlyWire FAFB v783',doi=archive['doi'],license_connectivity=archive['metadata']['license']['id'],commit_annotations=revision,files=inventory),indent=2)+'\n')
 print('FINISH flydata')
if __name__=='__main__':main()
