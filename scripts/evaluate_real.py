from pathlib import Path
import argparse, csv, json
import cv2
import pandas as pd
from src.gole_reader.pipeline import predict_image

ROOT=Path(__file__).resolve().parents[1]
def classify_error(message, predicted_pairs=None, expected_pairs=None):
    m=(message or '').lower()
    if 'detection_miss' in m or 'no plausible' in m: return 'detection_miss'
    if 'segmentation' in m or 'no glyph' in m: return 'segmentation'
    if 'validation' in m or 'expected length' in m or 'invalid' in m: return 'validation_reject'
    if predicted_pairs and expected_pairs and len(predicted_pairs)!=len(expected_pairs): return 'segmentation'
    if predicted_pairs and expected_pairs and predicted_pairs != expected_pairs: return 'wrong_class'
    return 'unknown_or_ordering'

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--manifest',default='data/real/labels.csv'); ap.add_argument('--model',default='models/glyph_cnn.pt'); args=ap.parse_args()
    manifest=ROOT/args.manifest; df=pd.read_csv(manifest, dtype={'image': str, 'tracking_number': str, 'expected_digits': int, 'source': str})
    if len(df)<30: raise SystemExit(f'Minimum test set is 30 real photos; found {len(df)}. 100+ is the target.')
    rows=[]
    for _,r in df.iterrows():
        path=ROOT/'data/real'/str(r['image']); image=cv2.imread(str(path))
        if image is None:
            rows.append({'image':r['image'],'expected':str(r['tracking_number']),'predicted':'','exact_match':False,'error_cause':'detection_miss','details':'image_not_readable'}); continue
        try:
            pred=predict_image(image,ROOT/args.model,int(r['expected_digits']))
            expected=str(r['tracking_number']).zfill(int(r['expected_digits']))
            exact=pred['tracking_number']==expected
            exp_padded=expected if len(expected)%2==0 else '0'+expected
            exp_pairs=[exp_padded[i:i+2] for i in range(0,len(exp_padded),2)]
            cause='none' if exact else ('ordering' if pred['pairs']==list(reversed(exp_pairs)) else 'wrong_class')
            rows.append({'image':r['image'],'expected':expected,'predicted':pred['tracking_number'],'exact_match':exact,'error_cause':cause,'details':json.dumps({'pairs':pred['pairs'],'confidence':pred['confidence'],'bbox':pred['region_bbox']})})
        except Exception as e:
            expected_digits=int(r['expected_digits'])
            expected_pair_count=(expected_digits+1)//2
            cause='segmentation' if 'glyph' in str(e).lower() or 'segment' in str(e).lower() else classify_error(str(e))
            if 'incompatible with detected pair count' in str(e).lower(): cause='segmentation'
            rows.append({'image':r['image'],'expected':str(r['tracking_number']),'predicted':'','exact_match':False,'error_cause':cause,'details':str(e)})
    out=ROOT/'reports'; out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'real_test_predictions.csv',index=False)
    exact=sum(x['exact_match'] for x in rows); total=len(rows)
    summary={'test_labels':total,'exact_matches':exact,'whole_number_exact_match_rate':exact/total,
             'error_counts':pd.Series([x['error_cause'] for x in rows]).value_counts().to_dict(),
             'status':'MEASURED ON REAL PHOTOS' }
    (out/'real_test_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps(summary,indent=2))
if __name__=='__main__': main()
