"""Loopback-only upload page for frozen research screening and visual diagnostics."""
import argparse
import hashlib
import io
import json
import math
import sys
import uuid
from datetime import datetime,timezone
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs,urlparse

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from app.workspace_paths import resolve_workspace_path
from scripts.hirschberg_all_image_review import digest,mesh_eyes,write_json
from scripts.hirschberg_review100_finetune import INITIAL
from research.hirschberg_localization.screening_eyelid_branch import ScreeningEyelidBranch,opening_features,infer as opening_infer
from research.hirschberg_localization.eyelid_segmentation import EyelidUNet,predict_mask
from scripts.hirschberg_crop256_review_pilot import padded_box
from scripts.export_hirschberg_review163_steps import decode,overlay,panel
from scripts.hirschberg_iris_geometry_stable_pilot import stable_model
from research.hirschberg_localization.iris_four_points import four_point_model,predict_four
from research.hirschberg_localization.iris_context import predict_with_context
from research.hirschberg_localization.pupil_iris_prior import make_model
from research.hirschberg_localization.direct_pupil_inference import predict as predict_direct_pupil
from scripts.export_clear_latest_landmarks import draw_eye
from scripts.hirschberg_localizer import network
from research.hirschberg_localization.automatic_upload import capture_assessment,mirror_preview,paired_eye_rois
from research.hirschberg_localization.iris_radius_qc import compare_diameters
from research.hirschberg_localization.binocular_guard import compare_eyes,capture_guard
from research.hirschberg_localization.input_contract import validate_input,human_review_only
from research.hirschberg_localization.screening_feedback import screening_feedback
from research.hirschberg_localization.real_reflex_review import save_review
from research.hirschberg_localization.reflex_roi_qc import diagnose as reflex_diagnose,guarded_infer,CONFIG as REFLEX_QC_CONFIG

STORE=resolve_workspace_path(ROOT/'artifacts/screening_uploads')
PAGE=resolve_workspace_path(ROOT/'research/hirschberg_localization/real_screening.html')
CLASS_RUN=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/screening_eyelid_branch_20261011_v1')
GEOMETRY_RUN=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/screening_verified_clear_directpupil_iris4_20261011_v1')
EYELID_RUN=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/eyelid_reviewed_20261011_v1')
PUPIL_RUN=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_direct_center_20261011_v1')
PUPIL_DEPLOY_RUN=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_color_features_20261012_v1')
PUPIL_DEPLOY_BRANCH='control'
PUPIL_DEPLOY_PATH=PUPIL_DEPLOY_RUN/(PUPIL_DEPLOY_BRANCH+'_final.pt')
IRIS_PATH=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/iris_four_reviewed_20261011_v1/iris_four_final.pt')
PUPIL_BASE=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/pupil_iris_reviewed_20261011_v1/pupil_final.pt')
LOCAL_RUN=resolve_workspace_path(ROOT/'research/hirschberg_localization/runs/crop256_human_review_20261010_v1')


def opening_overlay(image,box,eye,kinds):
    from PIL import ImageDraw
    canvas=draw_eye(image,box,eye,tuple(kinds)+(('eyelid',) if 'vector' in kinds else ()))
    geometry=eye.get('opening_geometry',{})
    if 'vector' in kinds and geometry.get('valid'):
        draw=ImageDraw.Draw(canvas)
        points=[(geometry[k][0]-box[0],geometry[k][1]-box[1]) for k in ('left_endpoint','right_endpoint')]
        draw.line(points,fill='#dd99ff',width=1)
        for x,y in points:draw.ellipse((x-3,y-3,x+3,y+3),outline='#dd99ff',width=2)
    return canvas


def screen_with_guards(classifier,record,orientation,fixation,policy='strict'):
    if policy not in ('strict','review_warnings'):
        raise ValueError('Unknown screening policy')
    if policy == 'review_warnings':
        import copy
        record=copy.deepcopy(record)
        warnings=[]
        soft={'mediapipe_iris_axis_ratio_outside_0_85_1_0','bilateral_iris_radius_difference_over_0_15'}
        for side,eye in record.get('eyes',{}).items():
            qc=eye.get('reflex_qc',{})
            reasons=qc.get('reasons',[])
            warnings.extend(side+':'+r for r in reasons if r in soft)
            if reasons and all(r in soft for r in reasons):
                qc['eligible_for_score']=True
            qc['reasons']=[r for r in reasons if r not in soft]
        comparison=record.get('binocular_comparison',{})
        if comparison.get('same_half_plane'):
            warnings.append('common_direction_ambiguous')
            comparison['same_half_plane']=False
        result=screen_with_guards(classifier,record,orientation,fixation,policy='strict')
        result.update(screening_policy=policy,quality_warnings=warnings)
        return result
    contract=record.get('input_contract')
    if contract is not None and not contract['eligible']:
        return {'status':'INCONCLUSIVE','reason':'invalid_input_contract','input_reasons':contract['reasons'],
                'class_proposal':None,'clinical_diagnosis':None,'classifier_called':False,'requires_human_review':True}
    def checked_classifier(*unused):
        captured=capture_guard({'status':'READY'},record['binocular_comparison'],fixation)
        if captured['status']=='INCONCLUSIVE':return {**captured,'classifier_called':False}
        return human_review_only(classifier())
    return guarded_infer(None,record,orientation,checked_classifier)


class Engine:
    def __init__(self):
        import torch
        self.torch=torch;torch.set_num_threads(4);self.device='cuda' if torch.cuda.is_available() else 'cpu'
        completion=json.loads((CLASS_RUN/'completion.json').read_text())
        self.classifier_sha256=digest(CLASS_RUN/'candidate_final.pt')
        assert self.classifier_sha256==completion['checkpoint_sha256']
        classifier=torch.load(CLASS_RUN/'candidate_final.pt',map_location=self.device,weights_only=True)
        self.fusion=ScreeningEyelidBranch().to(self.device)
        self.fusion.load_state_dict(classifier['state_dict']);self.fusion.eval()
        self.feature_mean=classifier['geometry_mean'];self.feature_std=classifier['geometry_std']
        self.opening_mean=classifier['opening_mean'];self.opening_std=classifier['opening_std']
        assert digest(EYELID_RUN/'candidate_final.pt')==classifier['config']['eyelid_checkpoint_sha256']
        self.eyelid=EyelidUNet().to(self.device)
        self.eyelid.load_state_dict(torch.load(EYELID_RUN/'candidate_final.pt',map_location=self.device,weights_only=True)['state_dict']);self.eyelid.eval()
        geometry_config=json.loads((GEOMETRY_RUN/'config.json').read_text(encoding='utf-8'))
        assert digest(PUPIL_RUN/'candidate_final.pt')==geometry_config['localizer_checkpoint_sha256']
        pupil_completion=json.loads((PUPIL_DEPLOY_RUN/'completion.json').read_text(encoding='utf-8'))
        pupil_sha256=digest(PUPIL_DEPLOY_PATH)
        assert pupil_sha256==pupil_completion['checkpoint_sha256'][PUPIL_DEPLOY_BRANCH]
        assert pupil_completion['complete'] and PUPIL_DEPLOY_BRANCH in pupil_completion['branches']
        assert digest(LOCAL_RUN/'final.pt')==geometry_config['reflex_checkpoint_sha256']
        assert digest(IRIS_PATH)==geometry_config['iris_checkpoint_sha256']
        self.checkpoints={'pupil_direct_center.pt':pupil_sha256,
                          'reflex_crop256.pt':digest(LOCAL_RUN/'final.pt'),
                          'iris_four.pt':digest(IRIS_PATH),'eyelid_UNet.pt':digest(EYELID_RUN/'candidate_final.pt'),'roi_seed192.pt':digest(INITIAL)}
        self.model_info={'classifier_name':'ResNet50 + Hirschberg + pupil–khe mi','version':'screening_eyelid_branch_20261011_v1',
                         'classifier_sha256':self.classifier_sha256,'localizers':self.checkpoints,
                         'pupil_version':PUPIL_DEPLOY_RUN.name,'pupil_checkpoint':str(PUPIL_DEPLOY_PATH.relative_to(ROOT)),
                         'pupil_branch':PUPIL_DEPLOY_BRANCH,
                         'pupil_train_mean_px':pupil_completion['comparison'][PUPIL_DEPLOY_BRANCH]['mean_px'],
                         'classifier_training_pupil_sha256':geometry_config['localizer_checkpoint_sha256'],
                         'updated_pupil_classifier_pair_independently_evaluated':False,
                         'independent_evaluation':False,'calibrated_probabilities':False}
        # Only frozen, label-independent ROIs are extracted; human points are never used.
        snapshot=json.loads((LOCAL_RUN/'snapshot.json').read_text(encoding='utf-8'))
        self.frozen_rois={r['item']['sha256']:r['eyes'] for r in snapshot}
        training_snapshot=json.loads((CLASS_RUN/'snapshot.json').read_text(encoding='utf-8'))
        for row in training_snapshot['records']:
            self.frozen_rois[row['sha256']]={side:row['proposal'][side] for side in ('image_left','image_right')}
        self.pr=network(torch,spatial_logits=True,targets=2).to(self.device)
        self.pr.load_state_dict(torch.load(LOCAL_RUN/'final.pt',map_location=self.device,weights_only=True)['state_dict']);self.pr.eval()
        self.pupil=make_model(torch,torch.load(PUPIL_BASE,map_location='cpu',weights_only=True)['state_dict']).to(self.device)
        self.pupil.load_state_dict(torch.load(PUPIL_DEPLOY_PATH,map_location=self.device,weights_only=True)['state_dict']);self.pupil.eval()
        self.iris=four_point_model(torch,stable_model(torch,torch.load(INITIAL,map_location='cpu',weights_only=True))).to(self.device)
        self.iris.load_state_dict(torch.load(IRIS_PATH,map_location=self.device,weights_only=True)['state_dict']);self.iris.eval()
        self.seed=network(torch,spatial_logits=True,targets=2).to(self.device)
        self.seed.load_state_dict(torch.load(INITIAL,map_location=self.device,weights_only=True)['state_dict']);self.seed.eval()

    def infer_current(self,model,image,proposal,mean,std,device):
        return opening_infer(model,image,proposal,mean,std,self.opening_mean,self.opening_std,device)

    def classify(self,image,record):
        proposal={}
        for side in ('image_left','image_right'):
            eye=record['eyes'][side];edges=eye.get('iris_edges')
            proposal[side]={**eye,'iris_left':edges[0] if edges else None,'iris_right':edges[1] if edges else None}
        result=self.infer_current(self.fusion,image,proposal,self.feature_mean,self.feature_std,self.device)
        result['classifier_called']=result['status']!='INCONCLUSIVE'
        return result

    def process(self,raw,name,orientation='unmirrored',kind='auto',fixation='confirmed',
                fixation_source='owner_attested_straight_gaze_upload_protocol_2026-10-15'):
        from PIL import Image,ImageDraw
        automatic=kind=='auto'
        if orientation not in ('auto','unmirrored','mirrored') or kind not in ('auto','fullface','bilateral'):raise ValueError('Chọn loại ảnh và xác minh hướng ảnh trước khi chạy.')
        if fixation not in ('unknown','confirmed','offaxis'):raise ValueError('Trạng thái hướng nhìn không hợp lệ.')
        with Image.open(io.BytesIO(raw)) as im:
            if im.format not in ('JPEG','PNG','WEBP'):raise ValueError('Chỉ nhận JPG, PNG hoặc WebP.')
            if im.width*im.height>25_000_000 or min(im.size)<16:raise ValueError('Ảnh phải từ 16 pixel mỗi chiều và không quá 25 megapixel.')
            suffix={'JPEG':'.jpg','PNG':'.png','WEBP':'.webp'}[im.format]
            image=im.convert('RGB');exif_orientation=im.getexif().get(274,1)
        key=uuid.uuid4().hex;folder=STORE/key;folder.mkdir(parents=True)
        (folder/('original'+suffix)).write_bytes(raw)
        record={'case_id':key,'filename':Path(name).name,'timestamp_utc':datetime.now(timezone.utc).isoformat(),
                'source_sha256':hashlib.sha256(raw).hexdigest(),'width':image.width,'height':image.height,
                'orientation':orientation,'input_kind':kind,'coordinate_space':'stored pixels; no rotation/unwarp',
                'exif_orientation':exif_orientation,'checkpoints':self.checkpoints,'model':self.model_info,
                'classifier_sha256':self.classifier_sha256,'clinical_diagnosis':None,
                'requires_human_review':True,'training_eligible':False,'eyes':{}}
        boxes={};iris_boxes={};contours={};mesh_geometry={};reason=None
        assessment=None
        if kind in ('auto','fullface'):
            import mediapipe as mp
            import numpy as np
            with mp.solutions.face_mesh.FaceMesh(static_image_mode=True,max_num_faces=2,refine_landmarks=True,min_detection_confidence=.5,min_tracking_confidence=.5) as mesh:
                result=mesh.process(np.array(image))
            count=len(result.multi_face_landmarks or [])
            record['detected_faces']=count
            assessment=capture_assessment(image,result.multi_face_landmarks or [],[])
            if automatic and count==1:kind='fullface'
            if count==1:
                eyes=mesh_eyes(result.multi_face_landmarks[0].landmark,image.width,image.height)
                for side,e in zip(('image_left','image_right'),eyes):
                    boxes[side]=e['bbox'];iris_boxes[side]=e['bbox'];contours[side]=e['eyelid_contour']
                    mesh_geometry[side]=e
                assessment=capture_assessment(image,result.multi_face_landmarks,eyes)
            elif count==0 and automatic:
                fallback,detector_info=paired_eye_rois(image)
                record['eye_roi_fallback']=detector_info
                if fallback:
                    boxes=dict(fallback);iris_boxes=dict(fallback);kind='bilateral_detected'
                    assessment.update(input_type='bilateral_detected',eye_count=2,eye_detection=detector_info)
                else:reason='Chưa tìm được khuôn mặt hoặc cặp hai mắt hợp lệ. Không tạo tọa độ giả.'
            else:reason='Không xác định được đúng một khuôn mặt. Hãy dùng ảnh có một người, hai mắt nhìn rõ.'
        if kind=='bilateral':
            boxes,detector_info=paired_eye_rois(image)
            iris_boxes=dict(boxes)
            record['eye_roi_fallback']=detector_info
            if not boxes:reason='Không xác định được cặp hai mắt. Cần review hoặc chụp lại.'
        record['automatic_capture']=assessment or capture_assessment(image,[],[])
        record['input_kind']=kind
        if orientation=='auto':
            orientation='unknown'
        record['orientation']=orientation
        frozen=self.frozen_rois.get(record['source_sha256'])
        if frozen:
            # Reproduce training preprocessing for exact-byte known images;
            # keep freshly detected contours only for the separate runtime QC.
            boxes={side:e['bbox'] for side,e in frozen.items()}
            iris_boxes={side:e.get('iris_bbox') for side,e in frozen.items()}
            for side,e in frozen.items():
                if not contours.get(side) and e.get('eyelid_contour'):contours[side]=e['eyelid_contour']
            record['roi_source']='exact_SHA_matched_frozen_detector_CNN_ROIs'
        else:
            boxes={side:padded_box(iris_boxes.get(side) or boxes.get(side),image.width,image.height)
                   for side in ('image_left','image_right')}
            method=record.get('eye_roi_fallback',{}).get('method','online_detector_CNN_ROI')
            record['roi_source']=method+'+10percent_padding' if kind=='bilateral_detected' else 'online_detector_CNN_ROI_plus10percent_padding'
        if record.get('detected_faces',0)>1 or exif_orientation!=1:
            boxes={};iris_boxes={};contours={}
        process=Image.new('RGB',(2160,525),'#202329');draw=ImageDraw.Draw(process)
        draw.text((10,8),'REAL IMAGE EXPERIMENT - AI PROPOSALS - NOT A DIAGNOSIS',fill='white')
        full=overlay(image,[0,0,image.width,image.height],{},())
        assets=[]
        for row,side in enumerate(('image_left','image_right')):
            box=boxes.get(side);eye,maps=decode(self.pr,image,box,side,self.torch,self.device,size=256)
            iris_box=iris_boxes.get(side)
            four,iris_context=predict_with_context(self.iris,image,iris_box,side,self.torch,self.device)
            edges=[four['iris_left'],four['iris_right']] if four else None
            pupil,pupil_maps,pupil_raw=predict_direct_pupil(self.pupil,image,box,side,four,self.torch,self.device)
            eye['pupil']=pupil;maps.update(pupil_maps);eye['raw_predictions']['pupil']=pupil_raw
            eye.update(iris_edges=edges,iris_four=four,iris_bbox=iris_context['used_bbox'],iris_context_metadata=iris_context,iris_scale_valid=False,eyelid_contour=contours.get(side,[]))
            if four:
                eye.update(four)
                eye.update(iris_center=[(four['iris_left'][0]+four['iris_right'][0])/2,(four['iris_top'][1]+four['iris_bottom'][1])/2],iris_diameter_px=math.dist(*edges))
            mp_iris=mesh_geometry.get(side)
            if mp_iris:
                mp_width=math.dist(mp_iris['iris_left'],mp_iris['iris_right'])
                mp_height=math.dist(mp_iris['iris_top'],mp_iris['iris_bottom'])
                eye['mediapipe_iris_geometry']={'center':mp_iris['iris_center'],'left':mp_iris['iris_left'],'right':mp_iris['iris_right'],
                    'top':mp_iris['iris_top'],'bottom':mp_iris['iris_bottom'],'landmark_bbox_axis_ratio':min(mp_width,mp_height)/max(mp_width,mp_height),
                    'source':'MediaPipe iris landmarks; points, not segmentation or fitted ellipse'}
            eye['detector_eyelid_contour']=eye['eyelid_contour']
            if box:
                pts,eye_mask,metadata=predict_mask(self.eyelid,image,box,side,self.device)
                eye['eyelid_branch_contour']=pts;eye['eyelid_prediction_metadata']=metadata
                from PIL import Image as PILImage
                PILImage.fromarray(eye_mask*255).save(folder/(side+'_eyelid_mask.png'))
                eye['eyelid_mask_url']=f'/results/{key}/{side}_eyelid_mask.png'
                if not eye['eyelid_contour'] and len(pts)>=3 and not metadata.get('touches_crop_edge'):
                    eye['eyelid_contour']=pts;eye['eyelid_qc_source']='CNN_eye_opening_proposal'
                else:eye['eyelid_qc_source']='detector_contour' if eye['eyelid_contour'] else 'unavailable'
                _,opening_details=opening_features({side:{**eye,'eyelid_contour':pts}})
                eye['opening_geometry']=opening_details[side]
            eye['reflex_qc'],search_mask=reflex_diagnose(image,eye)
            if eye['reflex_qc'].get('glint_candidates') and box:
                glint_crop=image.crop(box).convert('RGB');glint_draw=ImageDraw.Draw(glint_crop)
                for index,candidate in enumerate(eye['reflex_qc']['glint_candidates'],1):
                    x,y=candidate['xy'][0]-box[0],candidate['xy'][1]-box[1]
                    radius=max(5,max(candidate['size_px'])//2+3);color='#ffdc55' if index==1 else '#53d6d0'
                    glint_draw.ellipse((x-radius,y-radius,x+radius,y+radius),outline=color,width=2)
                    glint_draw.text((x+radius+1,y-radius),str(index),fill=color)
                glint_crop.save(folder/(side+'_reflex_glint_candidates.png'))
                eye['reflex_qc']['candidate_visualization']=f'/results/{key}/{side}_reflex_glint_candidates.png'
            axis_ratio=(eye.get('mediapipe_iris_geometry') or {}).get('landmark_bbox_axis_ratio')
            if axis_ratio is not None and not (.85 <= axis_ratio <= 1.0):
                eye['reflex_qc']['reasons'].append('mediapipe_iris_axis_ratio_outside_0_85_1_0')
                eye['reflex_qc']['eligible_for_score']=False
                eye['reflex_qc']['status']='Invalid Landmark / Low Confidence'
            if search_mask is not None:search_mask.save(folder/(side+'_reflex_search_mask.png'))
            parts={}
            if box:
                parts['crop']=image.crop(box);parts['crop'].save(folder/(side+'_crop.png'))
                for step,kinds in (('pupil',('pupil',)),('iris',('iris',)),('reflex',('reflex',)),('combined',('pupil','iris','reflex','vector'))):
                    parts[step]=opening_overlay(image,box,eye,kinds);parts[step].save(folder/(side+'_'+step+'.png'))
                assets.append({'side':side,'url':f'/results/{key}/{side}_combined.png'})
                for k,im in maps.items():im.save(folder/(side+'_'+k+'_heatmap.png'))
                if iris_box:image.crop(iris_box).save(folder/(side+'_iris_model_crop.png'))
                full.paste(opening_overlay(image,box,eye,('pupil','iris','reflex','vector')),(box[0],box[1]))
                for j,k in enumerate(('crop','pupil_heat','pupil','iris','reflex_heat','combined')):
                    im=maps.get('pupil') if k=='pupil_heat' else maps.get('reflex') if k=='reflex_heat' else parts.get(k)
                    process.paste(panel(im,k,side),(j*360,38+row*235))
            else:
                for j in range(6):process.paste(panel(None,'Unavailable',side),(j*360,38+row*235))
            record['eyes'][side]=eye
        iris_diameters=[record['eyes'][side].get('iris_diameter_px') for side in ('image_left','image_right')]
        record['binocular_iris_radius_qc']=compare_diameters(iris_diameters)
        if record['binocular_iris_radius_qc']['status']=='Invalid Landmark / Low Confidence':
            for side in ('image_left','image_right'):
                qc=record['eyes'][side]['reflex_qc'];qc['reasons'].append('bilateral_iris_radius_difference_over_0_15')
                qc['eligible_for_score']=False;qc['status']='Invalid Landmark / Low Confidence'
        record['fixation_confirmation']=fixation
        record['fixation_source']=fixation_source if fixation == 'confirmed' else None
        record['input_contract']=validate_input(record)
        for side,anatomical in record['input_contract']['anatomical_sides'].items():
            record['eyes'][side]['anatomical_side']=anatomical
        record['binocular_comparison']=compare_eyes(record,orientation)
        if orientation=='unknown':
            record['binocular_comparison'].update(frame='stored image axes; mirror history unknown',anatomical_sides_verified=False)
        record['reflex_qc_config']=REFLEX_QC_CONFIG.copy()
        # Both quality and capture gates run before the classifier: rejected
        # uploads expose no hidden class scores in JSON either.
        record['experimental_classifier_proposal']=screen_with_guards(lambda:self.classify(image,record),record,orientation,fixation)
        record['screening']=record['experimental_classifier_proposal']
        if automatic:
            proposal={side:{**record['eyes'][side], 'iris_left':(record['eyes'][side].get('iris_edges') or [None,None])[0], 'iris_right':(record['eyes'][side].get('iris_edges') or [None,None])[1]} for side in ('image_left','image_right')}
            record['model_preview']=(guarded_infer(None,record,orientation,lambda *unused:human_review_only(mirror_preview(self.infer_current,self.fusion,image,proposal,self.feature_mean,self.feature_std,self.device)))
                                     if record['input_contract']['eligible'] else record['screening'].copy())
            record['automatic_capture']['common_direction_flag']=record['binocular_comparison'].get('same_half_plane')
            record['automatic_capture']['fixation_status']=fixation
            record['automatic_capture']['fixation_verified']=fixation == 'confirmed'
            record['automatic_capture']['fixation_source']=record['fixation_source']
            record['automatic_capture']['fixation_note']='Attested by the project capture protocol; not inferred from still-image pixels.' if fixation == 'confirmed' else 'Not confirmed by capture metadata.'
        messages={'fixation_not_confirmed':'Chưa xác nhận nhìn nguồn sáng gần camera, hoặc ảnh đang nhìn xéo. Không kết luận từ ảnh này.',
                  'common_direction_ambiguous':'Hai vector phản xạ có thành phần cùng hướng. Có thể do điều kiện chụp/hướng nhìn hoặc sai điểm; vẫn có thể kèm lệch tương đối. Cần review hoặc ảnh nhìn nguồn sáng gần camera.',
                  'missing_binocular_geometry':'Thiếu pupil/reflex nhìn thấy hoặc scale iris ở ít nhất một mắt.',
                  'invalid_reflex_landmark':'Invalid Landmark / Low Confidence: reflex không đạt QC ROI hoặc vector, hoặc thiếu vùng mắt nhìn thấy. Không chạy classifier; cần sửa điểm/kiểm tra iris hoặc chụp lại. Đây là QC thử nghiệm, không phải kết luận bình thường.'}
        messages['invalid_input_contract']='Đầu vào chưa đủ điều kiện: '+', '.join(record['input_contract']['reasons'])
        record['reason_vi']=reason or messages.get(record['screening'].get('reason'))
        failed=record['screening'].get('failed_eyes',{})
        if failed and any(e.get('bbox') for e in record['eyes'].values()):
            names={'missing_or_nonfinite_geometry':'Thiếu pupil/reflex hoặc iris hợp lệ; chưa tính được vector', 'missing_visible_eye_boundary':'Chưa xác định được đường viền mí mắt', 'reflex_pupil_vector_exceeds_0_4R':'Khoảng cách pupil–reflex vượt gate nghiên cứu 0,4R', 'bilateral_iris_radius_difference_over_0_15':'Kích thước iris hai mắt chênh quá gate nghiên cứu 15%'}
            record['reason_vi']='; '.join(('Mắt trái ảnh: ' if side=='image_left' else 'Mắt phải ảnh: ')+', '.join(names.get(r,r) for r in reasons) for side,reasons in failed.items())
        record['feedback']=screening_feedback(record['screening'])
        record['reason_vi_diagnostic']=record['reason_vi']
        if record['screening']['status']=='INCONCLUSIVE':record['reason_vi']=record['feedback']['message']
        full.save(folder/'full_overlay.jpg',quality=95);process.save(folder/'process.jpg',quality=93)
        record['assets']={'full':f'/results/{key}/full_overlay.jpg','process':f'/results/{key}/process.jpg','json':f'/results/{key}/result.json','eyes':assets}
        write_json(folder/'result.json',record)
        return record


def result_file(url):
    if not url.startswith('/results/'):return None
    target=(STORE/url[len('/results/'):]).resolve()
    if not target.is_relative_to(STORE.resolve()) or not target.is_file():return None
    return target


def serve(port):
    engine=Engine();lock=Lock();STORE.mkdir(exist_ok=True)
    class Handler(BaseHTTPRequestHandler):
        def setup(self):super().setup();self.connection.settimeout(120)
        def log_message(self,*args):pass
        def reply(self,data,status=200,mime='application/json; charset=utf-8'):
            raw=data if isinstance(data,bytes) else json.dumps(data,ensure_ascii=False).encode('utf-8')
            self.send_response(status);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(raw)));self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(raw)
        def do_GET(self):
            url=urlparse(self.path).path
            if url=='/':return self.reply(PAGE.read_bytes(),mime='text/html; charset=utf-8')
            if url=='/api/health':return self.reply({'ready':True,'device':engine.device,'research_only':True,'model':engine.model_info})
            path=result_file(url)
            if path:
                types={'.jpg':'image/jpeg','.png':'image/png','.json':'application/json; charset=utf-8'}
                if path.suffix not in types:return self.reply({'error':'Not found'},404)
                return self.reply(path.read_bytes(),mime=types[path.suffix])
            self.reply({'error':'Not found'},404)
        def do_POST(self):
            parsed=urlparse(self.path)
            review_routes={f'/api/{k}-review':k for k in ('pupil','reflex','iris_left','iris_right','iris_top','iris_bottom')}
            if parsed.path not in ('/api/screen',*review_routes):return self.reply({'error':'Not found'},404)
            if self.headers.get('Origin') not in (None,f'http://127.0.0.1:{port}',f'http://localhost:{port}'):return self.reply({'error':'Origin rejected'},403)
            try:
                size=int(self.headers.get('Content-Length','0'))
                if not 0<size<=20*1024*1024:return self.reply({'error':'Ảnh phải có dữ liệu và không vượt 20 MB.'},413)
                query=parse_qs(parsed.query);raw=self.rfile.read(size)
                if len(raw)!=size:raise ValueError('Ảnh tải lên chưa đầy đủ.')
                if parsed.path in review_routes:
                    if size>16384:raise ValueError('Review quá lớn.')
                    payload=json.loads(raw)
                    payload['landmark']=review_routes[parsed.path]
                    return self.reply(save_review(STORE,payload))
                if not lock.acquire(blocking=False):return self.reply({'error':'Đang xử lý ảnh khác. Hãy chờ kết quả trước khi gửi thêm.'},409)
                try:data=engine.process(raw,query.get('name',['photo'])[0],query.get('orientation',['unmirrored'])[0],query.get('kind',['auto'])[0],query.get('fixation',['confirmed'])[0])
                finally:lock.release()
                self.reply(data)
            except Exception as exc:self.reply({'error':str(exc)},400)
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    print(f'REAL_SCREENING_URL=http://127.0.0.1:{port}',flush=True);server.serve_forever()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--port',type=int,default=8774)
    serve(parser.parse_args().port)
