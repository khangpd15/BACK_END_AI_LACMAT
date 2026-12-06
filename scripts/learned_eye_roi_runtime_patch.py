"""Versioned runtime transform for the trained, optional eye ROI detector."""
from pathlib import Path
import ast
POLICY='learned_eye_roi_eso_exo_v1'
def patch_engine(code,namespace='app.hirschberg_runtime.research.hirschberg_localization'):
 import_line=f'from {namespace}.learned_eye_roi import LearnedEyeROIs\n'
 if import_line not in code:code=import_line+code
 marker='        self.frozen_rois = {}'
 if 'self.roi_detector = LearnedEyeROIs' not in code:
  assert code.count(marker)==1
  code=code.replace(marker,"        self.roi_detector = LearnedEyeROIs(paths['eye_roi'], self.device) if 'eye_roi' in paths else None\n        if self.roi_detector is not None:\n            self.model_info['roi_policy'] = '"+POLICY+"'\n            self.checkpoints['eye_roi.pt'] = digest(paths['eye_roi'])\n"+marker)
 code=code.replace('paired_eye_rois(image)','paired_eye_rois(image, self.roi_detector)')
 old="boxes = {side: padded_box(iris_boxes.get(side) or boxes.get(side), image.width, image.height) for side in ('image_left', 'image_right')}"
 new="boxes = {side: boxes.get(side) if record.get('eye_roi_fallback', {}).get('roi_padding_applied') else padded_box(iris_boxes.get(side) or boxes.get(side), image.width, image.height) for side in ('image_left', 'image_right')}"
 assert old in code or new in code,'Cannot locate ROI padding rule'
 code=code.replace(old,new)
 ast.parse(code);return code
