import io
import json
from pathlib import Path
import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest
import src.profile_ui as profile_ui


def png(array):
    out=io.BytesIO(); Image.fromarray(array).save(out,format='PNG'); return out.getvalue()


def test_calibration_save_and_reference_workflow(tmp_path,monkeypatch):
    monkeypatch.setattr(profile_ui,'ROOT',tmp_path)
    image=np.random.default_rng(22).integers(0,256,(180,180,3),dtype=np.uint8)
    mask=np.zeros((180,180),np.uint8); mask[25:150,25:150]=1
    app=AppTest.from_file(Path(__file__).resolve().parents[1] / 'legacy_app.py',default_timeout=120).run()
    app.radio(key='workflow').set_value('Assembly calibration').run(timeout=120)
    assert not app.exception and not app.error
    app.radio(key='assembly_mode').set_value('Upload files').run()
    app.file_uploader(key='profile_cad').upload('cad.png',png(image)).run()
    app.file_uploader(key='profile_mask').upload('mask.png',png(mask)).run()
    app.file_uploader(key='profile_mapping').upload('map.json',json.dumps({'components':[{'id':1,'name':'part'}]}).encode()).run()
    app.file_uploader(key='profile_reference').upload('reference.png',png(image)).run(timeout=120)
    assert not app.exception and not app.error
    def records(points):
        return [{'cad_x':x,'cad_y':y,'reference_x':x,'reference_y':y} for x,y in points]
    fit_key=app.data_editor[0].key; check_key=app.data_editor[1].key
    app.session_state[fit_key]={'edited_rows':{},'added_rows':records([(5,5),(175,5),(175,175),(5,175),(90,90)]),'deleted_rows':[]}
    app.session_state[check_key]={'edited_rows':{},'added_rows':records([(40,40),(140,40),(40,140)]),'deleted_rows':[]}
    app.run(timeout=120)
    next(button for button in app.button if button.label=='Save new assembly profile').click().run(timeout=120)
    assert not app.exception and not app.error and app.success
    assert len(profile_ui.list_profiles(tmp_path)) == 1
    identifier=profile_ui.list_profiles(tmp_path)[0]['id']
    saved,_=profile_ui.load_profile(tmp_path,identifier)
    assert len(saved['calibration']['fit']) == 5 and len(saved['calibration']['check']) == 3
    assert not saved['calibration']['independent_reviewed']
    app.radio(key='workflow').set_value('Reference inspection').run(timeout=120)
    assert not app.exception and not app.error
    app.file_uploader[0].upload('target.png',png(image)).run()
    next(button for button in app.button if button.label=='Run reference inspection').click().run(timeout=120)
    assert not app.exception and not app.error and len(app.dataframe[0].value)==1
    assert app.dataframe[0].value.status.iloc[0] == 'uncertain'
    assert len(app.get('download_button')) == 4


def test_reviewed_synthetic_profile_inspection(tmp_path,monkeypatch):
    monkeypatch.setattr(profile_ui,'ROOT',tmp_path)
    image=np.random.default_rng(25).integers(0,256,(240,240,3),dtype=np.uint8)
    mask=np.zeros((240,240),np.uint8); mask[30:210,30:210]=1
    files={'cad':png(image),'reference':png(image),'mask':png(mask),'mapping':json.dumps({'components':[{'id':1,'name':'part'}]}).encode()}
    fit=[{'cad':p,'real':p} for p in [[5,5],[235,5],[235,235],[5,235],[120,120]]]
    check=[{'cad':p,'real':p} for p in [[55,55],[180,55],[55,180]]]
    cal={'fit':fit,'check':check,'reviewer':'synthetic known transform','independent_reviewed':True}
    profile_ui.save_profile(tmp_path,'synthetic',files,cal,{'1':{'dx':0,'dy':0,'present':True,'reviewed':True}})
    app=AppTest.from_file(Path(__file__).resolve().parents[1] / 'legacy_app.py',default_timeout=120).run()
    app.radio(key='workflow').set_value('Reference inspection').run(timeout=120)
    app.file_uploader[0].upload('target.png',png(image)).run()
    next(button for button in app.button if button.label=='Run reference inspection').click().run(timeout=120)
    assert not app.exception and not app.error
    assert app.dataframe[0].value.status.iloc[0]=='present'
    assert not app.dataframe[0].value.target_visible_asserted.iloc[0]
