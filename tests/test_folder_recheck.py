import pytest
from scripts.test_resnet50_folder import metrics

def test_unknown_and_inconclusive_do_not_become_normal_or_disappear_from_coverage():
    scores={'normal':.8,'esotropia':.1,'exotropia':.1}
    rows=[{'reference_label':'normal','proposal':'normal','scores':scores},
          {'reference_label':'esotropia','proposal':'normal','scores':scores},
          {'reference_label':None,'proposal':'normal','scores':scores},
          {'reference_label':'exotropia','proposal':None,'scores':None}]
    m=metrics(rows)
    assert m['labeled_files']==3 and m['scored']==2 and m['correct']==1
    assert m['accuracy']==.5 and m['labeled_coverage']==pytest.approx(2/3)
    assert m['end_to_end_correct_fraction']==pytest.approx(1/3)

def test_no_reference_labels_has_no_accuracy():
    m=metrics([{'reference_label':None,'proposal':'normal'}])
    assert m['accuracy'] is None and m['scored']==0


def test_baseline_checkpoint_reproduces_historical_train_scores():
    import json
    import torch
    from PIL import Image
    from scripts.test_resnet50_folder import ROOT,load_classifier,prepare,decode,make_localizer,CLASSES
    from app.workspace_paths import WORKSPACE
    torch.set_num_threads(4)
    run=ROOT/'research/hirschberg_training/runs/shared_602020_20261122_v1'
    ck=torch.load(run/'classifier_best.pt',map_location='cpu',weights_only=True)
    lc=torch.load(run/'localizer_best.pt',map_location='cpu',weights_only=True)
    model=load_classifier(torch,ck,'cnn')
    local=make_localizer(torch);local.load_state_dict(lc['state_dict'],strict=True);local.eval()
    rows={r['relative_path']:r for r in map(json.loads,(ROOT/'data/splits/hirschberg_602020_v1/train.jsonl').read_text(encoding='utf-8').splitlines())}
    historical=json.loads((run/'train_classifier_predictions.json').read_text(encoding='utf-8'))
    with torch.inference_mode():
        for old in (historical[0],historical[-1]):
            row=rows[old['relative_path']]
            with Image.open(WORKSPACE/row['relative_path']) as im:
                image=im.convert('RGB')
                if row['orientation']=='mirrored':image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
                array,transform=prepare(image,ck['size'])
            tensor=torch.tensor(array)[None]
            maps,_=local(tensor)
            _,geometry=decode(maps[0],{'row':row,'transform':transform})
            scores=model(tensor,((geometry-ck['geometry_mean'])/ck['geometry_std'])[None]).softmax(-1)[0]
            assert torch.allclose(scores,torch.tensor([old['scores'][label] for label in CLASSES]),atol=2e-4,rtol=2e-4)
    with pytest.raises(ValueError,match='Expected original CNN'):
        load_classifier(torch,{**ck,'architecture':'resnet50'},'cnn')
