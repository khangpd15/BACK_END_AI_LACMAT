from scripts.prepare_hirschberg_additional_training import roi_record


def test_roi_coordinates_preserve_source_and_hidden_targets():
    row = {'relative_path':'cropped_img/unknow_an.jpg', 'image_sha256':'sourcehash',
           'subject_id':'an', 'eye_roi_source_xyxy':[100, 200, 500, 350],
           'points':{'od_pupil':{'xy':[130, 240], 'visibility':'visible'},
                     'od_reflex':{'xy':None, 'visibility':'occluded'}},
           'iris_endpoints':{'od_iris_left':[120, 230], 'os_iris_left':None}}
    result = roi_record(row, 'processed/roi.png', 'croppedhash')
    assert result['points']['od_pupil']['xy'] == [30, 40]
    assert result['points']['od_reflex']['xy'] is None
    assert result['iris_endpoints']['od_iris_left'] == [20, 30]
    assert result['source_coordinate_offset_xy'] == [100, 200]
    assert result['subject_id'] == 'cropped_img:an'
    assert result['class_label'] is None and result['split'] == 'train'
    assert row['points']['od_pupil']['xy'] == [130, 240]
    assert result['source_image_sha256'] == 'sourcehash'
