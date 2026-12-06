"""Display fixed rejected HSV masks, not edited training images or tuning."""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import cv2
from PIL import Image,ImageDraw
from research.hirschberg_localization.data import ROOT,image_path
from research.hirschberg_localization.eye_crops import crop_eye
from scripts.benchmark_hirschberg_paper_pupil import OUT,PRIOR


def main():
    rows={r['relative_path']:r for r in json.loads((PRIOR/'development_snapshot.json').read_text())}
    qc=json.loads((OUT/'proposal_diagnostics.json').read_text());selected=[]
    for source in ('harschberg_data_detect','dataset_by_pedseye_manifest'):
        for reason in ('contour_touches_ROI_border','shape_or_area_gate'):
            found=next((q for q in qc if q['mode']=='corrected' and q['image'].startswith(source) and q['reason']==reason and 'roi_xyxy' in q),None)
            if found:selected.append(found)
    folder=OUT/'mask_diagnostics';folder.mkdir(exist_ok=False)
    for i,q in enumerate(selected,1):
        row=rows[q['image']]
        with Image.open(image_path(q['image'])) as im:crop,t=crop_eye(im.convert('RGB'),q['eye'],row['orientation'])
        x0,y0,x1,y1=q['roi_xyxy'];roi=crop.crop((x0,y0,x1,y1))
        mask=cv2.inRange(cv2.cvtColor(np.asarray(roi),cv2.COLOR_RGB2HSV),np.array([30,0,0],np.uint8),np.array([179,255,100],np.uint8))
        sheet=Image.new('RGB',(820,370),'#171a20');draw=ImageDraw.Draw(sheet)
        draw.text((10,10),f'{Path(q["image"]).name} {q["eye"]} | {q["reason"]}',fill='white')
        sheet.paste(roi.resize((360,280)),(10,55));sheet.paste(Image.fromarray(mask).resize((360,280),Image.Resampling.NEAREST),(420,55))
        draw.text((10,345),'Canonical source ROI (display resize only) / fixed paper HSV mask; no GT',fill='white')
        sheet.save(folder/f'{i:02}.png')
    print(json.dumps({'rendered':len(selected),'training_images_modified':False}))


if __name__=='__main__':main()
