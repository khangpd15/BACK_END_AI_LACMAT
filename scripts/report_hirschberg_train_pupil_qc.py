"""Validate completed human train QC and freeze an adjudication queue."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from app.workspace_paths import resolve_workspace_path
from research.hirschberg_localization.data import ROOT,sha,image_path
from research.hirschberg_localization.geometry import summarize
from scripts.audit_hirschberg_train_pupil_qc import OUT
from scripts.hirschberg_train_pupil_qc_review import LOG,build_record

DEST=resolve_workspace_path(ROOT/'research/hirschberg_localization/audits/train_pupil_qc_completed_v1')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,default=DEST);a=p.parse_args();dest=a.output.resolve()
    if dest.exists() or not dest.is_relative_to(ROOT):p.error('New workspace output required')
    queue=json.loads((OUT/'review_queue.json').read_text());by_key={(r['image'],r['eye']):r for r in queue};qhash=sha(OUT/'review_queue.json')
    history=[json.loads(l) for l in LOG.read_text(encoding='utf-8').splitlines() if l.strip()];latest={}
    for r in history:
        key=r['relative_path'],r['eye'];assert key in by_key and r['queue_sha256']==qhash
        source=by_key[key];assert r['image_sha256']==source['image_sha256']==sha(image_path(source['image']))
        assert r['subject_id']==source['subject_id'] and r['split']=='train' and r['review_id']==source['review_id']
        assert not r['annotations_modified'] and not r['training_crop_modified'] and r['stage1_GT_hidden'] and r['CNN_hidden']
        build_record(source,r['answers'],r['reviewer'],r['notes'],qhash)
        latest[key]=r
    assert latest.keys()==by_key.keys() and len(latest)==30
    records=[{**by_key[k],'qc':latest[k]} for k in by_key]
    pending=[{**r,'needs_crop_adjudication':r['qc']['answers']['crop_qc']!='ok',
              'needs_pupil_adjudication':r['qc']['answers']['pupil_label_qc']!='plausible'} for r in records
             if r['qc']['answers']['crop_qc']!='ok' or r['qc']['answers']['pupil_label_qc']!='plausible']
    counts={k:dict(Counter(r['qc']['answers'][k] for r in records)) for k in records[0]['qc']['answers']}
    groups={g:{'eyes':len(rs:=[r for r in records if r['selection_group']==g]),
               'crop_suspect':sum(r['qc']['answers']['crop_qc']=='suspect' for r in rs),
               'pupil_label_suspect':sum(r['qc']['answers']['pupil_label_qc']=='suspect' for r in rs),
               'pupil_error_input_px':summarize([r['matched_pupil_error_input_px'] for r in rs if r['matched_pupil_error_input_px'] is not None])}
            for g in ('high_pupil_error','random_control')}
    sources={s:{'eyes':len(rs:=[r for r in records if r['source']==s]),'crop_suspect':sum(r['qc']['answers']['crop_qc']=='suspect' for r in rs),
                'pupil_label_suspect':sum(r['qc']['answers']['pupil_label_qc']=='suspect' for r in rs)} for s in sorted({r['source'] for r in records})}
    protected=json.loads((OUT/'protected_before.json').read_text())
    for f in OUT.rglob('*'):
        if f.is_file():protected[f.relative_to(ROOT).as_posix()]=sha(f)
    protected[LOG.relative_to(ROOT).as_posix()]=sha(LOG)
    changes=[r for r,h in protected.items() if not (resolve_workspace_path(ROOT/r)).is_file() or sha(resolve_workspace_path(ROOT/r))!=h];assert not changes
    summary={'completed_eyes':30,'subjects':30,'counts':counts,'by_selection':groups,'by_source':sources,
             'adjudication_eyes':len(pending),'adjudication_subjects':len({r['subject_id'] for r in pending}),
             'confirmed_label_corrections':0,'annotations_modified':False,'trained':False,'validation_used':False,'test_used':False,
             'protected_count':len(protected),'protected_changes':changes}
    dest.mkdir(parents=True)
    for name,data in [('summary.json',summary),('review_snapshot.json',records),('adjudication_queue.json',pending),('protected_before.json',protected),
                      ('config.json',{'review_log_sha256':sha(LOG),'original_queue_sha256':qhash,'source_sha256':sha(Path(__file__))})]:
        (dest/name).write_text(json.dumps(data,indent=2,ensure_ascii=False),encoding='utf-8')
    lines=['# Human train pupil QC — completed','',json.dumps(summary,indent=2,ensure_ascii=False),'',
           'Suspect là yêu cầu xác nhận, không là tọa độ thay thế hoặc chứng cứ nhãn sai. Plausible không phải đo độ chính xác annotation. Không xóa train samples, đổi visibility hoặc loại outlier dựa trên QC này.',
           '', 'Lượt tiếp theo chỉ gồm union crop/label suspect. Source và eye ID giữ nguyên; người review tự vẽ bbox và/hoặc chấm tâm đồng tử với GT/CNN cũ ẩn. Cho phép unable/occluded/not_visible; không ép đoán. Proposals lưu riêng và chưa áp dụng vào train.',
           '', 'Những ghi chú “ok”, “s”, “not ok”, hoặc crop suspect nhưng label plausible chưa đủ để suy ra cách sửa. Orientation usual không đồng nghĩa ảnh không bị méo tỷ lệ. Không auto-rotate/unwarp ảnh.',
           '', '20 high-error +10 random controls, tối đa1 mắt/người: mẫu chọn lọc, không suy rộng tỷ lệ nghi ngờ ra268 mắt hoặc clinical performance. Ghi nhận reviewer có thể đã thấy annotation trước đây.',
           '', 'Giữ fixed23 validation và reserved12 fullface; chưa train lại. Sau xác nhận mới kiểm tra proposal bounds, crop inclusion, label displacement và iris consistency để quyết định snapshot mới.']
    (dest/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
