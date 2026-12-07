import json
from pathlib import Path

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

from src.dashboard import _png, _report
from src.reference_inspection import local_displacement
from src.synthetic_demo import synthetic_demo
from src.profile_engine import inspect_profile, prepare_profile


APP = Path(__file__).resolve().parents[1] / 'app.py'


def test_synthetic_demo_and_report_are_real_engine_outputs():
    files, profile, target = synthetic_demo()
    result = inspect_profile(prepare_profile(profile, files), target, [1,2,3])
    assert result['table'].set_index('stencil').status.to_dict() == {1:'present',2:'missing',3:'present'}
    result.update(name='Generated test',synthetic=True,duration=.1,calibration={'valid':True})
    payload=json.loads(_report(result))
    assert payload['synthetic'] is True and len(payload['components']) == 3
    assert payload['components'][1]['status'] == 'missing'
    assert cv2.imdecode(np.frombuffer(_png(result['real']),np.uint8),cv2.IMREAD_COLOR).shape == result['real'].shape


def test_not_observable_status_is_filterable_and_exported():
    app=AppTest.from_file(APP,default_timeout=120).run()
    app.button(key='run_inspection').click().run(timeout=120)
    result=app.session_state['assessment_result']
    row=result['table'].iloc[0].copy()
    row['status']='not_observable'; row['stencil']=99; row['component']='No stencil'
    row['reference_bbox_xywh']=None
    import pandas as pd
    result['table']=pd.concat([result['table'],row.to_frame().T],ignore_index=True)
    app.session_state['assessment_result']=result
    app.run()
    assert not app.exception and next(x for x in app.metric if x.label=='Not observable').value=='1'
    assert json.loads(_report(result))['components'][-1]['status']=='not_observable'
    assert pd.read_csv(__import__('io').StringIO(result['table'].to_csv(index=False))).status.iloc[-1]=='not_observable'
    app.radio(key='section').set_value('Component analysis').run()
    app.multiselect(key='component_status').set_value(['not_observable']).run()
    assert not app.exception and app.dataframe[0].value.status.tolist()==['not_observable']


def test_local_search_is_diagnostic_and_recovers_small_translation():
    rng=np.random.default_rng(42)
    reference=rng.integers(0,256,(120,120),dtype=np.uint8)
    target=np.zeros_like(reference)
    target[3:,2:]=reference[:-3,:-2]
    region=np.zeros_like(reference); region[35:85,35:85]=1
    dx,dy,score=local_displacement(reference,target,region)
    assert (dx,dy)==(2,3) and score>.99


def test_navigation_inspection_filter_and_reset():
    app=AppTest.from_file(APP,default_timeout=120).run()
    assert not app.exception and not app.error
    app.button(key='run_inspection').click().run(timeout=120)
    assert not app.exception and not app.error
    assert [(x.label,x.value) for x in app.metric[:4]] == [
        ('Components','3'),('Present','2'),('Absent appearance','1'),('Uncertain','0')]
    assert len(app.get('download_button'))==4
    app.slider(key='opacity').set_value(50).run()
    app.slider(key='zoom').set_value(2.0).run()
    app.slider(key='pan_x').set_value(25).run()
    app.slider(key='pan_y').set_value(75).run()
    app.checkbox(key='show_ids').uncheck().run()
    app.radio(key='image_view').set_value('Original').run()
    assert not app.exception and len(app.get('download_button'))==4
    app.radio(key='section').set_value('Component analysis').run()
    assert len(app.dataframe[0].value)==3
    app.multiselect(key='component_status').set_value(['missing']).run()
    assert len(app.dataframe[0].value)==1 and app.dataframe[0].value.status.iloc[0]=='missing'
    assert app.selectbox(key='component_details').value==2
    app.text_input(key='component_search').set_value('not found').run()
    assert len(app.dataframe[0].value)==0
    app.text_input(key='component_search').set_value('').run()
    app.selectbox(key='component_sort').select('Name').run()
    app.radio(key='section').set_value('Calibration and diagnostics').run(timeout=120)
    assert not app.exception and len(app.data_editor)==3
    app.button(key='apply_cal').click().run(timeout=120)
    assert not app.exception and app.success


def test_calibration_import_rejects_wrong_identity_and_accepts_valid_json():
    _,profile,_=synthetic_demo()
    app=AppTest.from_file(APP,default_timeout=120).run()
    app.radio(key='section').set_value('Calibration and diagnostics').run()
    bad={'cad_sha256':'0'*64, **profile['calibration']}
    app.file_uploader(key='cal_upload').upload('bad.json',json.dumps(bad).encode()).run()
    app.button(key='load_cal').click().run()
    assert app.error and 'does not match' in app.error[0].value
    app.file_uploader(key='cal_upload').upload('valid.json',json.dumps(profile['calibration']).encode()).run()
    app.button(key='load_cal').click().run()
    assert not app.error and not app.exception
    app.radio(key='section').set_value('System architecture').run()
    assert not app.exception and any('tolerance' in x.value.lower() for x in app.markdown)
    app.radio(key='section').set_value('Inspection workspace').run()
    app.button(key='reset').click().run()
    assert not app.exception and not app.metric


def test_uploads_are_per_session_and_input_changes_invalidate_results():
    files,_,target=synthetic_demo()
    app=AppTest.from_file(APP,default_timeout=120).run()
    app.selectbox(key='input_source').select('Upload assembly').run()
    for key,name,data in [('up_cad','cad.png',files['cad']),('up_mask','mask.png',files['mask']),
                          ('up_mapping','map.json',files['mapping']),('up_reference','ref.png',files['reference']),
                          ('up_target','target.png',target)]:
        app.file_uploader(key=key).upload(name,data).run(timeout=120)
    app.button(key='run_inspection').click().run(timeout=120)
    assert not app.exception and not app.error
    assert app.metric[3].value=='3'
    app.radio(key='section').set_value('Component analysis').run()
    assert len(app.dataframe[0].value)==3
    app.radio(key='section').set_value('Inspection workspace').run()
    assert app.selectbox(key='input_source').value == 'Upload assembly'
    assert app.metric[3].value=='3'
    second=AppTest.from_file(APP,default_timeout=120).run()
    assert not second.metric
    app.file_uploader(key='up_target').upload('bad.png',b'bad').run()
    assert not app.metric
    assert app.error and not app.exception


def test_uploaded_assembly_can_be_calibrated_in_session():
    files,profile,target=synthetic_demo()
    app=AppTest.from_file(APP,default_timeout=120).run()
    app.selectbox(key='input_source').select('Upload assembly').run()
    for key,name,data in [('up_cad','cad.png',files['cad']),('up_mask','mask.png',files['mask']),
                          ('up_mapping','map.json',files['mapping']),('up_reference','ref.png',files['reference']),
                          ('up_target','target.png',target)]:
        app.file_uploader(key=key).upload(name,data).run(timeout=120)
    app.radio(key='section').set_value('Calibration and diagnostics').run(timeout=120)
    def rows(pairs):
        return [{'CAD x':p['cad'][0],'CAD y':p['cad'][1],'Reference x':p['real'][0],
                 'Reference y':p['real'][1]} for p in pairs]
    fit,check,regions=app.data_editor
    app.session_state[fit.key]={'edited_rows':{},'added_rows':rows(profile['calibration']['fit']),'deleted_rows':[]}
    app.session_state[check.key]={'edited_rows':{},'added_rows':rows(profile['calibration']['check']),'deleted_rows':[]}
    app.session_state[regions.key]={'edited_rows':{i:{'Reviewed':True,'Present in reference':True} for i in range(3)},
                                    'added_rows':[],'deleted_rows':[]}
    app.text_input[0].set_value('Synthetic geometry reviewer')
    app.checkbox[0].check()
    app.button(key='apply_cal').click().run(timeout=120)
    assert not app.exception and not app.error
    app.selectbox(key='cal_component').select('2 · Synthetic fastener 2').run()
    app.file_uploader(key='empty_upload').upload('empty.png',files['empty:2']).run()
    app.checkbox(key='empty_review').check().run()
    app.button(key='apply_empty').click().run(timeout=120)
    assert not app.exception and not app.error
    app.radio(key='section').set_value('Inspection workspace').run()
    app.multiselect[0].set_value([1,2,3]).run()
    app.button(key='run_inspection').click().run(timeout=120)
    assert not app.exception and not app.error
    assert [m.value for m in app.metric[:4]] == ['3','2','1','0']
