"""Research screening classifier on frozen CNN geometry, never clinical deployment."""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path
from scripts.hirschberg_all_image_review import digest,read_jsonl,write_json
from scripts.export_hirschberg_geometry_features import FEATURES,features
from scripts.hirschberg_geometry_classifier import train_pipeline,metrics,LABELS
from research.hirschberg_localization.geometry import vector

WORK=resolve_workspace_path(ROOT/'data/reviews/hirschberg_review_all_v1')
EXPORT=resolve_workspace_path(ROOT/'data_after_review163_all618_v1')
OUT=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/review163_screening_geometry_20261009_v1')
MAP={'eso':'esotropia','exo':'exotropia','normal':'normal'}


def extract(prediction,orientation):
    if orientation not in ('unmirrored','mirrored'):return None
    vectors={}
    for side in ('image_left','image_right'):
        anatomical=('od' if side=='image_left' else 'os') if orientation=='unmirrored' else ('os' if side=='image_left' else 'od')
        eye=prediction['eyes'][side];diameter=eye.get('iris_diameter_px')
        if not eye.get('pupil') or not eye.get('reflex') or not isinstance(diameter,(int,float)) or not math.isfinite(diameter) or diameter<=0:return None
        vectors[anatomical]=vector(eye['pupil'],eye['reflex'],anatomical,orientation,diameter/2)
    values=features(vectors)
    return values if values and all(math.isfinite(v) for v in values.values()) else None


def infer(bundle,prediction,orientation):
    values=extract(prediction,orientation)
    if values is None:return {'status':'INCONCLUSIVE','reason':'missing verified orientation or bilateral CNN geometry','class_proposal':None,'clinical_diagnosis':None}
    scores=bundle['pipeline'].predict_proba([[values[k] for k in FEATURES]])[0]
    scores=dict(zip(bundle['pipeline'].classes_.tolist(),map(float,scores)))
    label=max(scores,key=scores.get)
    return {'status':'HUMAN_REVIEW','class_proposal':label,
            'screening_proposal':'POSSIBLE_ALIGNMENT_SIGN' if label!='normal' else 'NO_ALIGNMENT_SIGN_DETECTED',
            'uncalibrated_model_scores':scores,'clinical_diagnosis':None,'features':values,
            'warning':'Research proposal; scores are not calibrated disease probabilities; pseudostrabismus unsupported.'}


def train():
    import joblib
    assert not OUT.exists(),'Refuse overwrite'
    exported=json.loads((EXPORT/'completion.json').read_text())
    source=json.loads((EXPORT/'results.json').read_text(encoding='utf-8'))
    predictions={r['image_id']:r for r in source}
    reviews={r['image_id']:r for r in read_jsonl(WORK/'reviews.jsonl')}
    done=[r for r in reviews.values() if r['decision']=='reviewed'];assert len(done)==163
    usable=[];excluded=[]
    for review in done:
        key=review['image_id'];reasons=[]
        if review['group'] not in MAP:reasons.append('no supported class label')
        if not all(e.get('iris_scale_valid') and all(e['visibility'][k]=='visible' for k in ('pupil','reflex')) for e in review['eyes'].values()):reasons.append('human bilateral point/iris QC incomplete')
        predicted=predictions[key];assert predicted['source_sha256']==review['sha256']
        values=extract(predicted,review['orientation'])
        if values is None:reasons.append('CNN bilateral geometry missing or orientation unverified')
        if reasons:excluded.append({'image_id':key,'group':review['group'],'reasons':reasons});continue
        usable.append({'image_id':key,'subject_id':review['subject_id'],'class_label':MAP[review['group']],
                       'clinical_confirmed_as_reported_only':review.get('clinical_confirmed',False),
                       'original_split':review['original_split'],'feature_source':'CNN pupil/reflex and CNN iris radius',
                       **{'cnn_'+k:v for k,v in values.items()}})
    counts=Counter(r['class_label'] for r in usable)
    assert all(counts[k]>=2 for k in LABELS),counts
    OUT.mkdir(parents=True)
    protected=json.loads((EXPORT/'protected_after.json').read_text())
    for p in protected:protected[p]=digest(resolve_workspace_path(ROOT/p))
    for p in (EXPORT/'results.json',EXPORT/'completion.json',WORK/'reviews.jsonl',WORK/'reviews.latest.json',WORK/'active_proposals.json'):
        protected[str(p.relative_to(ROOT))]=digest(p)
    write_json(OUT/'protected_before.json',protected)
    write_json(OUT/'snapshot.json',{'human_reviews':done,'usable':usable,'excluded':excluded})
    config={'feature_names':list(FEATURES),'normalization':'predicted iris radius; GT endpoints never classifier input',
            'classifier':'StandardScaler + balanced LogisticRegression','C':1.,'solver':'lbfgs','max_iter':2000,'seed':42,
            'train_images':len(usable),'classes':dict(counts),'localizer_checkpoints':exported['checkpoints'],
            'feature_export_sha256':digest(EXPORT/'results.json'),'split':'all usable are TRAIN; no independent evaluation',
            'threshold_tuning':False,'subject_overlap_unresolved':True,'pseudostrabismus_supported':False,
            'clinical_labels_verified_independently':False,'auto_accept_calibrated':False,'runtime_promoted':False}
    write_json(OUT/'config.json',config)
    (OUT/'PROTOCOL.md').write_text('# Frozen research screening fit\n\n'+json.dumps(config,indent=2)+'\n\n'
        'Fit only53 complete-case reviewed images:25eso,13exo,15normal. All163 candidate images and every exclusion are recorded. '
        'Labels come from human/source class labels; clinical_confirmed checkbox is user-reported and not independently audited medical reference. '
        'No invented pseudostrabismus labels. Geometry is produced by frozen review163 pupil/reflex and iris CNN checkpoints; '
        'manual centers/radii never substituted into classifier features. Human bilateral visibility/iris confirmation used for training QC only. '
        'Existing Hirschberg vector normalization/sign/feature extraction unchanged. '
        'Fixed existing baseline StandardScaler and balanced LogisticRegression(C1,seed42), no tuning or best model selection. '
        'No random image split or CV accuracy claim: upstream CNN was already trained on these images, identities overlap unresolved, '
        'historical test/fullface12/real images training-exposed. TRAIN confusion and errors only. '
        'All inference proposals require human review; missing bilateral geometry or unverified orientation returns INCONCLUSIVE. '
        'Class normal does not resolve pseudostrabismus; output scores not calibrated disease probabilities. '
        'New research model only, no production/API/tool integration, no patient results or diagnosis. '
        'Preserve source images, labels, prior reports and checkpoints, active pointer.\n',encoding='utf-8')
    frozen={n:digest(OUT/n) for n in ('snapshot.json','config.json','PROTOCOL.md')};write_json(OUT/'frozen_hashes.json',frozen)
    model=train_pipeline(usable,'cnn_')
    bundle={'pipeline':model,'feature_names':FEATURES,'localizer_checkpoints':exported['checkpoints'],
            'research_only':True,'calibrated':False,'labels':list(LABELS),'manual_scale_required':False,
            'snapshot_sha256':frozen['snapshot.json'],'orientation_verification_required':True,'pseudostrabismus_supported':False}
    joblib.dump(bundle,OUT/'screening_geometry.joblib')
    x=[[r['cnn_'+k] for k in FEATURES] for r in usable];truth=[r['class_label'] for r in usable];labels=model.predict(x).tolist()
    report=metrics(truth,labels);report.update(role='TRAIN FIT ONLY',independent_evaluation=False,localizer_training_overlap=True)
    write_json(OUT/'training_fit_metrics.json',report)
    details=[dict(image_id=r['image_id'],subject_id=r['subject_id'],truth=y,**infer(bundle,predictions[r['image_id']],reviews[r['image_id']]['orientation'])) for r,y in zip(usable,truth)]
    write_json(OUT/'training_fit_predictions.json',details)
    write_json(OUT/'training_fit_errors.json',[r for r in details if r['truth']!=r['class_proposal']])
    from PIL import Image,ImageDraw
    chart=Image.new('RGB',(700,390),'white');draw=ImageDraw.Draw(chart);draw.text((20,12),'CONFUSION MATRIX - TRAIN FIT ONLY (not screening accuracy)',fill='black')
    for j,k in enumerate(LABELS):draw.text((190+j*160,60),k,fill='black')
    for i,k in enumerate(LABELS):
        draw.text((15,120+i*80),k,fill='black')
        for j,value in enumerate(report['confusion_rows_true_columns_predicted'][i]):
            x,y=175+j*160,95+i*80;draw.rectangle((x,y,x+145,y+65),fill='#cef0df' if i==j else '#eeeeee',outline='black');draw.text((x+60,y+25),str(value),fill='black')
    draw.text((20,360),'Rows: human/source labels. Columns: model proposal. No clinical validation.',fill='black');chart.save(OUT/'confusion_train_only.png')
    restored=joblib.load(OUT/'screening_geometry.joblib')
    assert restored['pipeline'].predict([[r['cnn_'+k] for k in FEATURES] for r in usable]).tolist()==labels
    current={p:digest(resolve_workspace_path(ROOT/p)) for p in protected};changes=[p for p in protected if protected[p]!=current[p]]
    write_json(OUT/'protected_after.json',current);assert not changes,changes
    (OUT/'REPORT.md').write_text('# Research screening classifier\n\n'
        f'Fit53 images (25esotropia,13exotropia,15normal);110/163 excluded by documented QC. Six dimensionless Hirschberg features from frozen CNN outputs.\n\n'
        f'TRAIN fit accuracy={report["accuracy"]:.4f}, balanced accuracy={report["balanced_accuracy"]:.4f}, macro F1={report["macro_f1"]:.4f}. '
        'These numbers describe training fit only; do not quote them as screening sensitivity/specificity, clinical accuracy or calibrated disease probabilities.\n\n'
        'No independent test and no clinical reference audit. Subject overlap unresolved; all upstream163 are training-exposed. '
        'No pseudostrabismus class. Clinical-confirmed checkbox records reviewer statement only. '
        'Model returns human-review proposals or INCONCLUSIVE; class normal is not proof of absence of strabismus. '
        'Original screening model, annotations, CNN checkpoints and active tool unchanged.\n',encoding='utf-8')
    write_json(OUT/'completion.json',{'training_images':len(usable),'excluded_images':len(excluded),'classes':dict(counts),
               'subjects_named':len({r['subject_id'] for r in usable}),'model_sha256':digest(OUT/'screening_geometry.joblib'),
               'protected_files':len(protected),'protected_changes':changes,'frozen_hashes':frozen,'independent_evaluation':False,
               'production_promoted':False,'script_sha256':digest(Path(__file__))})
    print(json.dumps({'output':str(OUT),'train_images':len(usable),'classes':dict(counts),'training_fit_only':report,'protected_changes':changes}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='mode',required=True)
    sub.add_parser('train')
    p=sub.add_parser('infer');p.add_argument('--model',type=Path,default=OUT/'screening_geometry.joblib');p.add_argument('--measurement',type=Path,required=True);p.add_argument('--localizer-manifest',type=Path,required=True);p.add_argument('--orientation',choices=('unmirrored','mirrored'),required=True)
    args=parser.parse_args()
    if args.mode=='train':train()
    else:
        import joblib
        bundle=joblib.load(args.model);meta=json.loads(args.localizer_manifest.read_text(encoding='utf-8'))
        assert meta['checkpoints']==bundle['localizer_checkpoints'],'Wrong localizer pair'
        print(json.dumps(infer(bundle,json.loads(args.measurement.read_text(encoding='utf-8')),args.orientation),indent=2))
