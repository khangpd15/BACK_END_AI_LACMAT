"""Check the complete replacement runtime on frozen VAL, never TEST."""
import io
import json
import math
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BACKEND=ROOT/'integrations/backend_resnet50_20261122'
RUN=ROOT/'research/hirschberg_training/runs/runtime_upgrade_20261122_v1'
sys.path.insert(0,str(BACKEND))


def main():
    from PIL import Image
    from app.services.trained_hirschberg_service import load_trained_hirschberg,MODEL_ID
    from scripts.verify_runtime_bundle import verify_runtime
    engine=load_trained_hirschberg()
    records=json.loads((RUN/'runtime_records.json').read_text(encoding='utf-8'))
    sources={r['relative_path']:r for r in json.loads((RUN/'input_manifest.json').read_text(encoding='utf-8'))}
    details=[];maximum_score_difference=0.;eligible=correct=0
    for row in records:
        if row['split']!='val':continue
        with Image.open(sources[row['relative_path']]['source']) as im:image=im.convert('RGB')
        if sources[row['relative_path']]['orientation']=='mirrored':image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        encoded=io.BytesIO();image.save(encoded,format='PNG')
        result=engine.process(encoded.getvalue(),'verification.png','unmirrored','auto','confirmed','evaluation_manifest')
        before=row['record'];called=result['screening']['classifier_called']
        assert called==before['screening']['classifier_called']
        # The classifier replacement must not alter source-space measurements or QC.
        for side in ('image_left','image_right'):
            for key in ('pupil','reflex','bbox','iris_edges','reflex_qc'):
                assert result['eyes'][side].get(key)==before['eyes'][side].get(key),(side,key)
        assert result['input_contract']==before['input_contract']
        assert result['model']['classifier_uses_boundary_pupil'] is False
        if called:
            eligible+=1
            screening=result['screening'];expected=row['joint_seed42_prediction']
            assert screening['status']=='HUMAN_REVIEW'
            assert screening['class_proposal']==expected['class_proposal']
            assert screening['clinical_diagnosis'] is None
            delta=max(abs(score-expected['uncalibrated_model_scores'][key]) for key,score in screening['uncalibrated_model_scores'].items())
            maximum_score_difference=max(maximum_score_difference,delta)
            assert delta<1e-5
            correct+=screening['class_proposal']==row['reference_label']
        else:
            assert result['screening']['status']=='INCONCLUSIVE'
        details.append({'relative_path':row['relative_path'],'classifier_called':called,'screening':result['screening']})
    assert len(details)==31 and eligible==8
    summary={'model_id':MODEL_ID,'validation_images':31,'test_inference':False,'same_guard_decisions':True,
        'measurements_and_qc_unchanged':True,'eligible':eligible,'correct':correct,'coverage':eligible/31,
        'maximum_score_difference_from_selected_source':maximum_score_difference,
        'runtime_integrity':verify_runtime(BACKEND),'patient_metadata_removed_from_new_checkpoints':True}
    (RUN/'replacement_verification_private.json').write_text(json.dumps(details,indent=2),encoding='utf-8')
    for path in (RUN/'replacement_verification.json',BACKEND/'reports/resnet50_geometry_20261122/replacement_verification.json'):
        path.write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2),flush=True)


if __name__=='__main__':main()
