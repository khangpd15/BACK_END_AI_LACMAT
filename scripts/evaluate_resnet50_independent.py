"""Evaluate a locked model ONLY on an explicitly attested new independent cohort."""
import argparse,json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from research.hirschberg_training.resnet50_finetune_search import build_model,classification_assessment
from research.hirschberg_training.data import decode
from research.hirschberg_training.models import make_localizer
from scripts.hirschberg_localizer import prepare
from scripts.prepare_hirschberg_602020 import sha,CLASSES

def validate_cohort(document,known):
    if document.get('cohort_role')!='independent_test' or document.get('independence_attested') is not True: raise ValueError('Independent cohort attestation required')
    subjects={r['subject_id'] for r in known}; hashes={r['image_sha256'] for r in known}
    if not document.get('records'): raise ValueError('Empty cohort')
    seen=set()
    for r in document['records']:
        if r['image_sha256'] in seen: raise ValueError('Duplicate independent image hash')
        seen.add(r['image_sha256'])
        if r['subject_id'] in subjects or r['image_sha256'] in hashes: raise ValueError('Historical patient/image overlap')
        if r.get('orientation') not in ('mirrored','unmirrored') or r.get('fixation')!='confirmed': raise ValueError('Capture metadata missing')
        if r.get('class_label') not in CLASSES or not r.get('label_source') or r.get('subject_identity_status')!='owner_confirmed': raise ValueError('Unverified reference labels/identity')
        path=(ROOT/r['relative_path']).resolve()
        if not path.is_relative_to(ROOT/'data/independent'): raise ValueError('New cohort images must be in data/independent, never uploads or development sets')

def evaluate(args):
    import torch
    from PIL import Image
    if args.output.exists(): raise ValueError('Refusing overwrite')
    known=[json.loads(l) for l in (ROOT/'data/splits/hirschberg_602020_v1/all.jsonl').read_text(encoding='utf-8').splitlines()]
    historical=json.loads((ROOT/'data/reviews/hirschberg_review_all_v1/manifest.json').read_text(encoding='utf-8'))
    known += [{'subject_id':r.get('subject_id',''), 'image_sha256':r['sha256']} for r in historical['items']]
    latest=json.loads((ROOT/'data/reviews/hirschberg_review_all_v1/reviews.latest.json').read_text(encoding='utf-8'))
    known += [{'subject_id':r.get('subject_id',''), 'image_sha256':r['sha256']} for r in latest]
    doc=json.loads(args.manifest.read_text(encoding='utf-8'));validate_cohort(doc,known)
    bundle=json.loads((args.run/'bundle.json').read_text()); assert sha(args.run/'classifier_best.pt')==bundle['classifier']['sha256']
    ck=torch.load(args.run/'classifier_best.pt',map_location='cpu',weights_only=True)
    model=build_model(torch,ck['config']);model.load_state_dict(ck['state_dict'],strict=True);model.eval()
    lp=ROOT/bundle['localizer']['path']; assert sha(lp)==bundle['localizer']['sha256']
    lc=torch.load(lp,map_location='cpu',weights_only=True); local=make_localizer(torch);local.load_state_dict(lc['state_dict']);local.eval()
    examples=[]; torch.set_num_threads(4)
    with torch.inference_mode():
        for row in doc['records']:
            path=ROOT/row['relative_path']; assert sha(path)==row['image_sha256']
            with Image.open(path) as im:
                im=im.convert('RGB'); row={**row,'width':im.width,'height':im.height}
                if row['orientation']=='mirrored': im=im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                array,transform=prepare(im,ck['size'])
            tensor=torch.tensor(array); maps,_=local(tensor[None]); _,geometry=decode(maps[0],{'row':row,'transform':transform})
            examples.append({'row':row,'image':tensor,'geometry':geometry,'class':CLASSES.index(row['class_label'])})
    metric,details=classification_assessment(model,examples,ck['geometry_mean'],ck['geometry_std'],torch,'cpu',ck['config']['batch_size'])
    metric['subjects']=len({e['row']['subject_id'] for e in examples})
    args.output.mkdir(parents=True);(args.output/'metrics.json').write_text(json.dumps(metric,indent=2));(args.output/'predictions.json').write_text(json.dumps(details,indent=2))
    print(json.dumps(metric))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--manifest',type=Path,required=True);p.add_argument('--output',type=Path,required=True);evaluate(p.parse_args())
