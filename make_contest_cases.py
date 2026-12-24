"""Generate original deterministic competition fixtures; no external data or models."""
from pathlib import Path
import struct,zlib,json

ROOT=Path(__file__).resolve().parent/'cases'
def put(path,text):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(text.encode('utf8'))
def j(path,data):put(path,json.dumps(data,ensure_ascii=False,indent=2)+'\n')
def png(path,w,h,boxes):
    def chunk(kind,body):
        return struct.pack('>I',len(body))+kind+body+struct.pack('>I',zlib.crc32(kind+body)&0xffffffff)
    px=bytearray((32,44,58)*(w*h))
    for x,y,ww,hh,rgb in boxes:
        for yy in range(y,y+hh):
            for xx in range(x,x+ww):
                n=3*(yy*w+xx); px[n:n+3]=bytes(rgb)
    raw=b''.join(b'\0'+px[i*w*3:(i+1)*w*3] for i in range(h))
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(raw))+chunk(b'IEND',b''))

def generate():
    a=ROOT/'01-blue';a.mkdir(parents=True,exist_ok=True)
    red=[16,16,16,16];blue=[80,48,16,16]
    j(a/'GT.json',dict(images=[dict(id=1,file_name='scene.png',width=128,height=96)],categories=[dict(id=1,name='red'),dict(id=2,name='blue')],annotations=[dict(id=11,image_id=1,category_id=1,bbox=red),dict(id=12,image_id=1,category_id=2,bbox=blue)]))
    def p(c,b,s):return dict(image_id=1,category_id=c,bbox=b,score=s)
    j(a/'A.json',[p(1,red,.95),p(1,[17,16,16,16],.80)])
    j(a/'B.json',[p(1,red,.95),p(2,blue,.95)])
    png(a/'scene.png',128,96,[(*red,(227,75,77)),(*blue,(69,151,245))])
    b=ROOT/'02-cross'
    j(b/'images.json',dict(classes=['orange','cyan'],images=[dict(id='scene',width=128,height=128,label_file='scene.txt')]))
    gt='0 0.375 0.5 0.25 0.25\n1 0.4375 0.5 0.25 0.25\n'
    put(b/'GT/scene.txt',gt);put(b/'A/scene.txt','0 0.4375 0.5 0.25 0.25 0.95\n1 0.375 0.5 0.25 0.25 0.90\n')
    put(b/'B/scene.txt','0 0.375 0.5 0.25 0.25 0.95\n1 0.4375 0.5 0.25 0.25 0.90\n')
    png(b/'scene.png',128,128,[(32,48,32,32,(240,169,57)),(40,48,32,32,(64,207,214))])
    c=ROOT/'03-empty'
    j(c/'images.json',dict(classes=['tile'],images=[dict(id='tile',width=128,height=96,label_file='tile.txt')]))
    for lane in ('GT','A','B'):put(c/lane/'tile.txt','')
    put(c/'missing-GT/not-tile.txt','')
    png(c/'scene.png',128,96,[]);png(c/'wrong-size.png',129,96,[])
if __name__=='__main__':generate()
