from __future__ import annotations
import argparse, csv, json, random, subprocess
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

ROOT = Path(__file__).resolve().parents[1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--count', type=int, default=500)
    ap.add_argument('--font', type=Path, default=ROOT/'assets/GoleStandard.ttf')
    ap.add_argument('--out', type=Path, default=ROOT/'data/synthetic')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed); np.random.seed(args.seed)
    if not (ROOT/'data/gole_pua_map.json').exists():
        subprocess.run(['node', 'src/node/gole_adapter.js', 'glyphs'], cwd=ROOT, check=True)
    mapping = {x['pair']: x['pua'] for x in json.loads((ROOT/'data/gole_pua_map.json').read_text())}
    if not args.font.exists():
        raise SystemExit(f'Missing official PUA TTF: {args.font}. Download the unmodified font from the official fonts repository.')
    args.out.mkdir(parents=True, exist_ok=True)
    glyph_dir = args.out/'glyphs'
    for c in range(100): (glyph_dir/f'{c:02d}').mkdir(parents=True, exist_ok=True)
    rows=[]
    for idx in range(args.count):
        n_digits = random.randint(8, 21)
        # Synthetic IDs intentionally include leading zeros in a subset.
        digits = ''.join(str(random.randrange(10)) for _ in range(n_digits))
        if idx % 7 == 0: digits = '0' + digits[1:]
        padded = digits if len(digits)%2==0 else '0'+digits
        pairs=[padded[i:i+2] for i in range(0,len(padded),2)]
        W,H=1000,520
        img=Image.new('RGB',(W,H),(random.randint(235,255),)*3)
        d=ImageDraw.Draw(img)
        # Fictional shipping label only; no personal data.
        d.rectangle((25,25,975,495),outline=(40,40,40),width=3)
        d.text((55,48),'PARCEL / SAMPLE LOGISTICS',fill=(20,20,20))
        d.text((55,90),f'SHIP TO: FICTIONAL CUSTOMER {idx:04d}',fill=(30,30,30))
        d.text((55,122),'HYDERABAD 500000  |  DEMO LABEL - NOT FOR SHIPPING',fill=(30,30,30))
        d.text((55,170),'TRACKING NUMBER (GOLE)',fill=(15,15,15))
        font_size=max(42,min(76,600//max(len(pairs),1)))
        font=ImageFont.truetype(str(args.font),font_size)
        x=55; y=210
        for j,pair in enumerate(pairs):
            glyph=mapping[pair]
            gf=ImageFont.truetype(str(args.font),font_size)
            d.text((x,y),glyph,font=gf,fill=(5,5,5),embedded_color=False)
            # Save isolated official-font glyph crop with the corresponding class.
            bbox=d.textbbox((x,y),glyph,font=gf)
            crop=img.crop((max(0,bbox[0]-4),max(0,bbox[1]-4),min(W,bbox[2]+4),min(H,bbox[3]+4))).convert('L')
            if crop.width and crop.height:
                canvas=Image.new('L',(max(crop.size)+12,max(crop.size)+12),255)
                canvas.paste(crop,((canvas.width-crop.width)//2,(canvas.height-crop.height)//2))
                canvas=canvas.resize((64,64))
                canvas.save(glyph_dir/f'{int(pair):02d}'/f'{idx:06d}_{j:02d}.png')
            x += int(font_size*.92)
        # Barcode is generated separately and never overlapped by the Gole region.
        bx,by=570,340
        for k in range(90):
            bw=random.choice([2,3,4,6])
            if random.random()>.42: d.rectangle((bx,by,bx+bw,by+95),fill=(0,0,0))
            bx+=bw+random.randint(1,3)
            if bx>940: break
        d.text((570,445),'SAMPLE BARCODE - SYNTHETIC',fill=(0,0,0))
        # Photographic nuisance: mild blur, illumination gradient, noise and perspective.
        arr=np.array(img)
        if random.random()<.55: arr=cv2.GaussianBlur(arr,(3,3),random.uniform(.2,1.0))
        if random.random()<.7:
            grad=np.linspace(random.uniform(.78,.98),1.0,W,dtype=np.float32)[None,:,None]
            arr=np.clip(arr.astype(np.float32)*grad,0,255).astype(np.uint8)
        if random.random()<.65:
            noise=np.random.normal(0,random.uniform(1,5),arr.shape).astype(np.int16)
            arr=np.clip(arr.astype(np.int16)+noise,0,255).astype(np.uint8)
        if random.random()<.8:
            src=np.float32([[0,0],[W-1,0],[W-1,H-1],[0,H-1]])
            margin=random.randint(0,35)
            dst=np.float32([[margin,random.randint(0,20)],[W-1-random.randint(0,30),margin],[W-1,H-1-random.randint(0,30)],[random.randint(0,25),H-1]])
            M=cv2.getPerspectiveTransform(src,dst)
            arr=cv2.warpPerspective(arr,M,(W,H),borderMode=cv2.BORDER_CONSTANT,borderValue=(245,245,245))
        name=f'label_{idx:06d}.jpg'
        cv2.imwrite(str(args.out/name),cv2.cvtColor(arr,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,random.randint(72,96)])
        rows.append({'image':name,'tracking_number':digits,'expected_digits':len(digits),'source':'synthetic','barcode_untouched':True})
    with (args.out/'labels.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(f'Generated {len(rows)} synthetic labels and {sum(1 for _ in glyph_dir.rglob("*.png"))} glyph crops.')
if __name__=='__main__': main()
