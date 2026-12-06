import copy
import hashlib
import json
from pathlib import Path

import pytest
from PIL import Image

from scripts.hirschberg_crop256_review_pilot import padded_box
from scripts.hirschberg_localizer import prepare, inverse
from scripts.hirschberg_reviewed_incremental_train import crop_input
from research.hirschberg_localization.eye_crops import to_crop, to_source
from scripts import hirschberg_all_image_review as review_tool


@pytest.mark.parametrize('side', ['image_left','image_right'])
def test_nonsquare_source_roundtrip_at256(side):
    image=Image.new('RGB',(1000,300))
    crop, transform=crop_input(image,[400,40,800,190],side)
    _,(sx,sy,left,top)=prepare(crop,256)
    source=[510.25,97.75]
    local=to_crop(source,transform)
    decoded=inverse([local[0]*sx+left,local[1]*sy+top],(sx,sy,left,top))
    assert to_source(decoded,transform)==pytest.approx(source)


def test_padding_clips_without_moving_seed():
    assert padded_box([0,10,100,90],100,100)==[0,2,100,98]
    assert padded_box([2,2,2,10],100,100) is None
    assert padded_box([0,0,float('nan'),20],100,100) is None


def test_recovery_checks_id_and_exact_bytes(tmp_path,monkeypatch):
    monkeypatch.setattr(review_tool,'ROOT',tmp_path)
    work=tmp_path/'work';(work/'eso').mkdir(parents=True)
    good=b'original bytes';sha=hashlib.sha256(good).hexdigest()
    wrong=work/'eso/img_id__wrong.png';wrong.write_bytes(b'wrong')
    correct=work/'eso/img_id__good.png';correct.write_bytes(good)
    item={'source_paths':['missing.png'],'sha256':sha,'image_id':'img_id'}
    assert review_tool.resolve_review_image(item,work)==correct
    correct.unlink()
    with pytest.raises(FileNotFoundError):review_tool.resolve_review_image(item,work)


def test_server_returns_new_candidate_but_opens_saved_human_review(tmp_path,monkeypatch):
    """Regression: a reviewed image can explicitly load AI without altering GT."""
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    from unittest.mock import patch
    monkeypatch.setattr(review_tool,'ROOT',tmp_path)
    html=tmp_path/'research/hirschberg_localization/all_image_review.html'
    html.parent.mkdir(parents=True);html.write_text('test')
    work=tmp_path/'work';work.mkdir()
    item={'image_id':'one','source_paths':['source.png'],'group':'normal','split':'train'}
    human={'image_id':'one','decision':'reviewed','eyes':{'image_left':{'pupil':[12,13]}}}
    before=copy.deepcopy(human)
    candidate={'image_id':'one','method':'new','image_left':{'pupil':[30,31]}}
    (work/'manifest.json').write_text(json.dumps({'items':[item]}))
    (work/'reviews.jsonl').write_text(json.dumps(human)+'\n')
    (work/'proposals.jsonl').write_text(json.dumps({'image_id':'one','method':'old'})+'\n')
    path=tmp_path/'candidate.jsonl';path.write_text(json.dumps(candidate)+'\n')
    (work/'active_proposals.json').write_text(json.dumps({'path':path.name,'sha256':review_tool.digest(path)}))
    ready=threading.Event();holder={}
    def server_factory(address, handler):
        server=ThreadingHTTPServer(('127.0.0.1',0),handler);holder['server']=server;ready.set();return server
    with patch.object(review_tool,'ThreadingHTTPServer',server_factory):
        thread=threading.Thread(target=review_tool.serve,args=(work,0),daemon=True);thread.start()
        assert ready.wait(5)
        server=holder['server']
        try:
            url=f'http://127.0.0.1:{server.server_port}/api/item?id=one'
            with urllib.request.urlopen(url,timeout=5) as response:result=json.load(response)
            assert result['proposal']==candidate
            assert result['review']==before
            assert json.loads((work/'reviews.jsonl').read_text())==before
        finally:server.shutdown();server.server_close();thread.join(5)
