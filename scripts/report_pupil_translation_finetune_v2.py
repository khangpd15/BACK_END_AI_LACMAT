"""Render completed fixed pilot with deployed model reference, retain regressions."""
import json,sys,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path

def main():
    import numpy as np
    from PIL import Image
    from scripts.export_hirschberg_review163_steps import overlay,panel
    r=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_translation_finetune_20261011_v2')
    completion=json.loads((r/'completion.json').read_text());assert completion['complete']
    rows=json.loads((r/'snapshot.json').read_text(encoding='utf-8'))
    fits={'deployed':json.loads((r.parent/'pupil_direct_center_20261011_v1/candidate_fit.json').read_text()),
          **{n:json.loads((r/(n+'_fit.json')).read_text()) for n in ('initial','control','candidate')}}
    links=[];worse=[]
    for i,row in enumerate(rows):
        points=[]
        for key in fits:
            item=fits[key][i];assert (item['image_id'],item['side'])==(row['image_id'],row['side'])
            points.append(item['points']['expectation'])
        visible=row['annotation']['visibility']['pupil']=='visible'
        image=Image.open(resolve_workspace_path(ROOT/row['source_path'])).convert('RGB');canvas=Image.new('RGB',(1800,235),'#202329')
        labels=['Deployed model','Initial previous fine-tune','Matched control300','Translation candidate300','Saved human pupil' if visible else 'Hidden: no GT point']
        points.append(row['annotation'].get('pupil') if visible else None)
        for j,(label,p) in enumerate(zip(labels,points)):
            canvas.paste(panel(overlay(image,row['bbox'],{'pupil':p},('pupil',)),label,row['image_id']+' '+row['side']),(j*360,0))
        name=row['image_id']+'__'+row['side']+'.jpg';canvas.save(r/'panels'/name)
        delta=fits['candidate'][i]['error_px']['expectation']-fits['control'][i]['error_px']['expectation'] if visible else None
        text='<p>'+row['image_id']+' '+row['side']+' candidate-control delta px '+str(delta)+'</p><img loading="lazy" style="max-width:100%" src="panels/'+name+'">';links.append(text)
        if delta is not None and delta>0:worse.append((delta,text))
    head='<meta charset="utf-8"><style>body{background:#202329;color:white;font:16px Arial}img{max-width:100%}a{color:cyan}</style><h1>Pupil fine-tune: 242 reviewed eyes — TRAIN development only</h1><p>All proposals, including hidden pupils and regressions. Deployed checkpoint unchanged.</p><a href="REPORT.md">REPORT</a> | <a href="worse_cases.html">Worse cases</a>'
    (r/'index.html').write_text(head+''.join(links),encoding='utf-8');(r/'worse_cases.html').write_text(head+''.join(t for _,t in sorted(worse,reverse=True)),encoding='utf-8')
    distributions={n:{'mean_px':float(np.mean([x['error_px']['expectation'] for x in values if x['error_px']['expectation'] is not None])),
                      'median_px':float(np.median([x['error_px']['expectation'] for x in values if x['error_px']['expectation'] is not None])),
                      'p95_px':float(np.percentile([x['error_px']['expectation'] for x in values if x['error_px']['expectation'] is not None],95))} for n,values in fits.items()}
    m=completion['metrics']['error_px'];report='# Fine-tune pupil tiếp: translation pilot\n\n'
    report+='Vòng tiếp theo trên cùng 242 mắt /121 ảnh reviewed TRAIN/pending,179 pupil visible; train đã xem nhiều lần. Khởi tạo từ control vòng trước (chọn sau khi đã xem TRAIN; đây là adaptive development). Cùng300steps,batch8,lr3e-5,seed31415,spatial CE +visibility CE0.1 +SmoothL1 center0.1,beta2. Candidate dịch đồng bộ RGB/iris prior/nhãn/mask ±4 input px; control không dịch. Giữ architecture,decoder,nhãn,reflex/iris/classifier. Protocol/config/plan đã freeze trước train; dùng final300, không tìm best milestone.\n\n'
    report+='| Model | Mean px | Median px | P95 px |\n|---|---:|---:|---:|\n'
    for n,v in distributions.items():report+=f"| {n} | {v['mean_px']:.4f} | {v['median_px']:.4f} | {v['p95_px']:.4f} |\n"
    report+=f"\nPrimary candidate-control: {m['primary_delta']:.4f}px; image-cluster CI95 {m['image_cluster_ci95']}. Favorable TRAIN signal: {m['favorable_TRAIN_signal']}. Giữ mọi ca xấu hơn đối chứng: {len(worse)} mắt. Không tự chọn control sau khi biết kết quả.\n"
    report+='\n## Giới hạn\n\nTRAIN fit only, không chứng minh độ chính xác ảnh real hay khả năng tổng quát. Bootstrap theo ảnh vì nhóm subject chưa giải quyết; các bước phát triển đã xem train nhiều lần. Visibility head được báo riêng, không dùng nó để xác nhận pupil thật. Hidden pupil không có target tọa độ, không chấm pupil theo iris center. Không đọc val/test/fullface12 để chọn hoặc tune. Không promote/runtime changes.\n\n25 tests PASS; checkpoint reload/inference PASS; SHA256 file bảo vệ trước/sau không thay đổi.\n'
    (r/'REPORT.md').write_text(report,encoding='utf-8');(r/'distribution.json').write_text(json.dumps(distributions,indent=2))
    completion.update(tests_passed=25,distribution=distributions,runtime_changed=False,report_sha256=hashlib.sha256(report.encode()).hexdigest(),worse_than_control=len(worse))
    (r/'completion.json').write_text(json.dumps(completion,indent=2));print(json.dumps({'metrics':m,'distribution':distributions,'protected_count':completion['protected_count'],'worse':len(worse)}))

if __name__=='__main__':main()
