import csv
import pytest
from scripts.hirschberg_geometry_classifier import load_rows,train_pipeline,propose
from scripts.export_hirschberg_geometry_features import FEATURES


def row(subject,split,label,value):
    return {'relative_path':subject+'.png','subject_id':subject,'split':split,'class_label':label,
            'cnn_all_points_visible':'True',**{prefix+k:str(value) for prefix in ('cnn_','reference_') for k in FEATURES}}


def test_feature_csv_rejects_subject_leakage_and_missing_features(tmp_path):
    rows=[row('same','train','normal',1),row('same','val','normal',1)]
    rows[1]['relative_path']='other.png'
    path=tmp_path/'features.csv'
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with pytest.raises(ValueError,match='Subject crosses'):
        load_rows(path)
    rows[1]['subject_id']='different';rows[1]['cnn_od_nasal']=''
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    with pytest.raises(ValueError,match='Missing/nonfinite'):
        load_rows(path)


def test_scaler_fits_training_only():
    training=[row('a','train','normal',0),row('b','train','esotropia',2),row('c','train','exotropia',4)]
    model=train_pipeline(training,'cnn_')
    assert model.steps[0][1].mean_.tolist()==[2.]*len(FEATURES)
    model.predict([[1000.]*len(FEATURES)])
    assert model.steps[0][1].mean_.tolist()==[2.]*len(FEATURES)


def test_inference_missing_scale_is_inconclusive_and_model_mismatch_rejected():
    bundle={'cnn_checkpoint_sha256':'expected'}
    measurement={'localizer_checkpoint_sha256':'expected','status':'HUMAN_REVIEW','geometry_proposals':{'od':None,'os':None}}
    assert propose(bundle,measurement)['status']=='INCONCLUSIVE'
    measurement['localizer_checkpoint_sha256']='wrong'
    with pytest.raises(ValueError,match='checkpoint'):
        propose(bundle,measurement)
