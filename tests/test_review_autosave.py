import copy
import json
import threading
import urllib.error
import urllib.request
import pytest

from research.hirschberg_training.review_autosave import ReviewStore,RevisionConflict
from scripts.serve_localizer_review import create_server
from scripts.prepare_hirschberg_602020 import sha


def queue():
    return {'train_only':True,'items':[{'image_sha256':h,'subject_id':h,'width':100,'height':100,
            'targets':{'od_pupil':{'xy':None,'visibility':'unknown','reviewed':False}}} for h in ('a','b')]}


def edit_state(store,digest='a',point=None):
    state=store.load()
    state['reviewer']='isolated_test_reviewer';state['attested']=True
    state['edits'][digest]={'od_pupil':{'xy':point or [25.,30.],'visibility':'visible','reviewed':True}}
    return state


def test_restart_and_journal_recover_saved_points_even_with_corrupt_snapshot(tmp_path):
    store=ReviewStore(tmp_path,queue(),'fingerprint')
    store.save(edit_state(store),0,'first')
    store.save(edit_state(store,point=[26.,31.]),1,'second')
    (tmp_path/'draft.json').write_text('{broken')
    with (tmp_path/'edits.jsonl').open('ab') as f:f.write(b'{interrupted')
    recovered=ReviewStore(tmp_path,queue(),'fingerprint')
    assert recovered.load()['revision']==2
    assert recovered.load()['edits']['a']['od_pupil']['xy']==[26.,31.]
    assert list(tmp_path.glob('interrupted_journal_*.bak'))
    recovered.save(edit_state(recovered,'b'),2,'third')
    assert ReviewStore(tmp_path,queue(),'fingerprint').load()['revision']==3


def test_idempotent_retry_and_stale_revision_cannot_overwrite_progress(tmp_path):
    store=ReviewStore(tmp_path,queue(),'fingerprint')
    payload=edit_state(store);store.save(payload,0,'first')
    assert store.save(payload,0,'first')['revision']==1
    with pytest.raises(RevisionConflict):store.save(edit_state(store,'b'),0,'stale')
    assert 'b' not in store.load()['edits']


def test_export_requires_human_confirmation_and_excludes_rejected_images(tmp_path):
    store=ReviewStore(tmp_path,queue(),'fingerprint')
    with pytest.raises(ValueError):store.export()
    payload=edit_state(store);payload['edits']['b']=copy.deepcopy(payload['edits']['a'])
    payload['excluded_images']['b']='owner_rejected_blurry'
    store.save(payload,0,'first')
    result=store.export()
    assert len(result['records'])==1 and result['records'][0]['image_sha256']=='a'
    assert result['selection_policy']=='reviewed_images_only'
    assert json.loads((tmp_path/'localizer_train_human_reviews.json').read_text())==result


def test_unknown_visibility_cannot_be_marked_as_reviewed(tmp_path):
    store=ReviewStore(tmp_path,queue(),'fingerprint');payload=edit_state(store)
    payload['edits']['a']['od_pupil']['visibility']='unknown'
    with pytest.raises(ValueError,match='explicit visibility'):store.save(payload,0,'bad')
    assert store.load()['revision']==0


def test_live_http_autosave_survives_service_restart_and_images_are_not_upscaled(tmp_path):
    from PIL import Image
    image=tmp_path/'sample.png';Image.new('RGB',(100,100)).save(image);digest=sha(image)
    q=queue();q['items']=q['items'][:1]
    q['items'][0].update(image_sha256=digest,image='sample.png',relative_path='sample.png',orientation='unmirrored',
                         needs_review=['od_pupil'],ai_proposals={'od_pupil':None})
    path=tmp_path/'queue.json';path.write_text(json.dumps(q))
    workspace=tmp_path/'saved'
    def start():
        server=create_server(path,workspace,0,allowed_root=tmp_path)
        thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        return server,thread,f'http://127.0.0.1:{server.server_address[1]}'
    server,thread,url=start()
    try:
        html=urllib.request.urlopen(url).read().decode()
        assert 'width:auto;height:auto' in html and '__AUTOSAVE_CONFIG__' not in html
        assert urllib.request.urlopen(url+'/image/'+digest).read()==image.read_bytes()
        state=edit_state(server.review_store,digest)
        request=urllib.request.Request(url+'/api/save',data=json.dumps({'state':state,'base_revision':0,'op_id':'http-save'}).encode(),
            headers={'Content-Type':'application/json','X-Review-Token':server.review_token})
        assert json.load(urllib.request.urlopen(request))['revision']==1
        with pytest.raises(urllib.error.HTTPError) as error:urllib.request.urlopen(url+'/api/state')
        assert error.value.code==403
    finally:server.shutdown();server.server_close();thread.join()
    server,thread,url=start()
    try:
        request=urllib.request.Request(url+'/api/state',headers={'X-Review-Token':server.review_token})
        recovered=json.load(urllib.request.urlopen(request))
        assert recovered['revision']==1 and recovered['edits'][digest]['od_pupil']['xy']==[25.,30.]
    finally:server.shutdown();server.server_close();thread.join()
