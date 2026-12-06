"""Research-only geometry classifier. Train split fits all preprocessing; validation is development only."""
import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from research.hirschberg_localization.data import sha
from scripts.export_hirschberg_geometry_features import FEATURES,features

LABELS=('normal','esotropia','exotropia')


def load_rows(path):
    import math
    with path.open(encoding='utf-8-sig',newline='') as handle:
        rows=list(csv.DictReader(handle))
    seen={};images=set()
    for row in rows:
        if row['split'] not in ('train','val'):raise ValueError('Development classifier must not read test rows')
        if row['class_label'] not in LABELS:raise ValueError('Unknown disease label')
        if not row['subject_id']:raise ValueError('Missing subject identity')
        if row['relative_path'] in images:raise ValueError('Duplicate image')
        images.add(row['relative_path'])
        if row['subject_id'] in seen and seen[row['subject_id']]!=row['split']:raise ValueError('Subject crosses train/validation')
        seen[row['subject_id']]=row['split']
        for prefix in ('cnn_','reference_'):
            for key in FEATURES:
                if not row.get(prefix+key) or not math.isfinite(float(row[prefix+key])):
                    raise ValueError('Missing/nonfinite geometry feature')
    return rows


def train_pipeline(training,prefix):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    model=make_pipeline(StandardScaler(),LogisticRegression(C=1.,class_weight='balanced',solver='lbfgs',max_iter=2000,random_state=42))
    x=[[float(r[prefix+k]) for k in FEATURES] for r in training]
    y=[r['class_label'] for r in training]
    model.fit(x,y)
    return model


def metrics(truth,prediction):
    from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,confusion_matrix,classification_report
    return {'images':len(truth),'accuracy':accuracy_score(truth,prediction),
            'balanced_accuracy':balanced_accuracy_score(truth,prediction),
            'macro_f1':f1_score(truth,prediction,labels=list(LABELS),average='macro',zero_division=0),
            'labels':list(LABELS),'confusion_rows_true_columns_predicted':confusion_matrix(truth,prediction,labels=list(LABELS)).tolist(),
            'class_metrics':classification_report(truth,prediction,labels=list(LABELS),output_dict=True,zero_division=0)}


def propose(bundle,measurement):
    if measurement.get('localizer_checkpoint_sha256')!=bundle['cnn_checkpoint_sha256']:
        raise ValueError('Measurement must come from the classifier training localizer checkpoint')
    if measurement.get('status')=='INCONCLUSIVE':return {'status':'INCONCLUSIVE','class_proposal':None,'reason':'localizer QC'}
    values=features(measurement.get('geometry_proposals',{'od':None,'os':None}))
    if values is None:return {'status':'INCONCLUSIVE','class_proposal':None,'reason':'missing bilateral iris-normalized pupil geometry'}
    if measurement.get('scale_source')!='human-reviewed endpoints':
        raise ValueError('This pilot expects reviewed iris scale; automatic scale has not been validated')
    import math
    if not all(math.isfinite(float(v)) for v in values.values()):raise ValueError('Nonfinite feature')
    model=bundle['pipeline'];x=[[values[k] for k in FEATURES]]
    probabilities=model.predict_proba(x)[0]
    return {'status':'HUMAN_REVIEW','class_proposal':str(model.predict(x)[0]),
            'uncalibrated_class_probabilities':dict(zip(model.classes_.tolist(),probabilities.tolist())),
            'clinical_diagnosis':None,'auto_accept_calibrated':False,'features':values}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='mode',required=True)
    p=sub.add_parser('train');p.add_argument('--features',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p=sub.add_parser('infer');p.add_argument('--model',type=Path,required=True);p.add_argument('--measurement',type=Path,required=True)
    args=parser.parse_args()
    import joblib
    if args.mode=='infer':
        print(json.dumps(propose(joblib.load(args.model),json.loads(args.measurement.read_text(encoding='utf-8-sig'))),indent=2))
        return
    if args.output.exists():parser.error('Refusing to overwrite classifier experiment')
    rows=load_rows(args.features)
    training=[r for r in rows if r['split']=='train' and r['cnn_all_points_visible']=='True']
    validation=[r for r in rows if r['split']=='val' and r['cnn_all_points_visible']=='True']
    from collections import Counter
    train_counts=Counter(r['class_label'] for r in training)
    if any(train_counts[label]<2 for label in LABELS):parser.error('Need at least two train subjects per class to fit exploratory classifier; more required for reliable evaluation')
    if not validation or set(r['class_label'] for r in validation)!=set(LABELS):parser.error('Validation must contain all three classes')
    metadata=json.loads(args.features.with_suffix('.summary.json').read_text(encoding='utf-8'))
    cnn=train_pipeline(training,'cnn_')
    reference=train_pipeline(training,'reference_')
    from sklearn.dummy import DummyClassifier
    dummy=DummyClassifier(strategy='most_frequent').fit([[0] for _ in training],[r['class_label'] for r in training])
    truth=[r['class_label'] for r in validation]
    cnn_predictions=cnn.predict([[float(r['cnn_'+k]) for k in FEATURES] for r in validation]).tolist()
    reference_predictions=reference.predict([[float(r['reference_'+k]) for k in FEATURES] for r in validation]).tolist()
    baseline_predictions=dummy.predict([[0] for _ in validation]).tolist()
    report={'training_images':len(training),'training_subjects':len({r['subject_id'] for r in training}),
            'validation_images':len(validation),'train_classes':dict(train_counts),
            'cnn_geometry':metrics(truth,cnn_predictions),'human_center_geometry_diagnostic':metrics(truth,reference_predictions),
            'most_frequent_baseline':metrics(truth,baseline_predictions),
            'validation_predictions':[{'image':r['relative_path'],'truth':y,'cnn_class':p,'human_center_diagnostic_class':rp}
                                       for r,y,p,rp in zip(validation,truth,cnn_predictions,reference_predictions)],
            'feature_hash':sha(args.features),'cnn_checkpoint_sha256':metadata['checkpoint_sha256'],
            'manual_reference_iris_scale_required':True,'fresh_external_test':False,
            'validation_used_previously_for_cnn_selection':True,'hyperparameter_search_performed':False,
            'reference_center_classifier_is_diagnostic_only':True,'auto_accept_calibrated':False,
            'scope':'complete-case, human-scale-assisted development pilot, not independent screening accuracy'}
    args.output.mkdir(parents=True)
    bundle={'pipeline':cnn,'feature_names':FEATURES,'cnn_checkpoint_sha256':metadata['checkpoint_sha256'],
            'manual_scale_required':True,'training_subjects':sorted({r['subject_id'] for r in training})}
    joblib.dump(bundle,args.output/'cnn_geometry.joblib')
    (args.output/'features_snapshot.csv').write_bytes(args.features.read_bytes())
    (args.output/'evaluation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    (args.output/'config.json').write_text(json.dumps({'classifier':'standard_scaler_logistic_regression',
        'C':1.,'class_weight':'balanced','seed':42,'fit_preprocessing_on':'train_only',
        'feature_source_metadata':metadata,'feature_names':FEATURES},indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('validation_predictions',)},indent=2))


if __name__=='__main__':main()
