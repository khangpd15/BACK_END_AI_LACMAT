"""Evaluate the frozen CNN baseline, then pair results with the saved ResNet50 recheck."""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.test_resnet50_folder import run,CLASSES,sha


def compare(out,previous):
    read=lambda folder,name:json.loads((folder/name).read_text(encoding='utf-8'))
    cnn=read(out,'predictions.json');resnet=read(previous,'predictions.json')
    a={r['relative_path']:r for r in cnn};b={r['relative_path']:r for r in resnet}
    if a.keys()!=b.keys():raise ValueError('Comparison requires identical source files')
    for key in a:
        if (a[key]['sha256'],a[key]['reference_label'])!=(b[key]['sha256'],b[key]['reference_label']):
            raise ValueError('Comparison hash or label mismatch: '+key)
    cp=read(out,'protocol.json');rp=read(previous,'protocol.json')
    if cp['localizer_sha256']!=rp['localizer_sha256']:raise ValueError('Different localizers')
    cs=read(out,'summary.json');rs=read(previous,'summary.json')
    paired=[]
    for key,c in a.items():
        r=b[key]
        paired.append({'relative_path':key,'sha256':c['sha256'],'reference_label':c['reference_label'],
                       'cnn':c['proposal'],'resnet50':r['proposal'],'cnn_correct':c.get('matches_reference'),
                       'resnet50_correct':r.get('matches_reference'),'frozen_split_overlap':c['frozen_split_overlap']})
    labeled=[r for r in paired if r['reference_label']]
    stats={'cnn_only_correct':sum(r['cnn_correct'] is True and r['resnet50_correct'] is False for r in labeled),
           'resnet50_only_correct':sum(r['resnet50_correct'] is True and r['cnn_correct'] is False for r in labeled),
           'both_correct':sum(r['cnn_correct'] is True and r['resnet50_correct'] is True for r in labeled),
           'both_wrong':sum(r['cnn_correct'] is False and r['resnet50_correct'] is False for r in labeled)}
    result={'same_source_files_and_labels':True,'same_localizer':True,'independent_test':False,
            'previous_report':str(previous),'cnn_classifier_sha256':cp['classifier_sha256'],
            'resnet50_classifier_sha256':rp['classifier_sha256'],
            'by_file':{'cnn':cs['all_labeled_files'],'resnet50':rs['all_labeled_files']},
            'deduplicated':{'cnn':cs['unique_nonconflicting_images'],'resnet50':rs['unique_nonconflicting_images']},
            'paired_counts_by_file':stats}
    (out/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    with (out/'comparison.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(paired[0]));writer.writeheader();writer.writerows(paired)
    c=cs['all_labeled_files'];r=rs['all_labeled_files']
    lines=['','## So sánh cùng ảnh với ResNet-50','',
           'Đã đối chiếu từng đường dẫn, SHA và nhãn tham chiếu: hai lượt dùng cùng ảnh và cùng localizer. Giữ chuẩn hóa ảnh/geometry gốc riêng của mỗi classifier. Không thay mô hình theo kết quả này.','',
           '| Chỉ số | CNN + Geometry | ResNet-50 + Geometry |','|---|---:|---:|']
    for key,label in [('accuracy','Accuracy'),('balanced_accuracy','Balanced accuracy'),('macro_precision','Macro precision'),('macro_recall','Macro recall'),('macro_f1','Macro F1'),('nll','NLL')]:
        lines.append(f'| {label} | {c[key]:.4f} | {r[key]:.4f} |')
    for label in CLASSES:
        lines.append(f"| Recall {label} | {c['per_class_recall'][label]:.4f} | {r['per_class_recall'][label]:.4f} |")
    lines.extend(['',f"Chênh lệch accuracy CNN − ResNet-50: {(c['accuracy']-r['accuracy'])*100:+.2f} điểm phần trăm.",
                  f'Đối chiếu theo file có nhãn: {stats}.',
                  '', '**Các ảnh có exposure phát triển lịch sử; đây không phải bằng chứng tổng quát hóa trên TEST độc lập.** Không dùng để chọn checkpoint hoặc tinh chỉnh hyperparameter.',
                  '', '`comparison.csv` chứa dự đoán hai mô hình từng ảnh; `comparison.json` chứa metrics theo file và SHA duy nhất.'])
    with (out/'REPORT.md').open('a',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')
    shutil.copyfile(Path(__file__),out/'comparison_source_snapshot.py')
    with (out/'index.html').open('a',encoding='utf-8') as f:
        f.write('<p><a href="REPORT.md">Report and model comparison</a> | <a href="comparison.csv">Paired predictions CSV</a></p>')
    complete=read(out,'completion.json');complete['comparison_verified_same_inputs']=True
    (out/'completion.json').write_text(json.dumps(complete,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path('D:/IMAGE_REAL_STRABISMUS'))
    p.add_argument('--output',type=Path,default=ROOT/'reports/image_real_strabismus_cnn_geometry_20261122_v1')
    p.add_argument('--run',type=Path,default=ROOT/'research/hirschberg_training/runs/shared_602020_20261122_v1')
    p.add_argument('--compare-to',type=Path,default=ROOT/'reports/image_real_strabismus_resnet50_20261122_v1')
    p.add_argument('--device',default='cuda')
    p.add_argument('--owner-confirmed-capture',action='store_true')
    p.add_argument('--owner-confirmed-labels',action='store_true')
    args=p.parse_args();args.classifier_kind='cnn'
    # Verify the old result remains intact through this new run.
    before={f.name:sha(f) for f in args.compare_to.iterdir() if f.is_file()}
    run(args);compare(args.output,args.compare_to)
    assert before=={f.name:sha(f) for f in args.compare_to.iterdir() if f.is_file()}
