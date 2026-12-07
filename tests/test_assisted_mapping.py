import cv2
import numpy as np
import pytest

from src.assisted_mapping import inspect_assisted, proposed_region, validate_box
from src.profiles import load_profile, save_profile
from tests.test_profiles import inputs


def test_review_box_validation_and_profile_roundtrip(tmp_path):
    files=inputs(); regions={'1':{'decision':'approved','reviewed':True,'present':True,
                                 'reference_box':[4,4,20,20],'dx':0,'dy':0}}
    identifier=save_profile(tmp_path,'reviewed',files,{},regions)
    profile,_=load_profile(tmp_path,identifier)
    assert profile['regions']['1']['reference_box']==[4,4,20,20]
    regions['1']['reviewed']=False
    with pytest.raises(ValueError,match='explicitly reviewed'):
        save_profile(tmp_path,'invalid',files,{},regions)
    with pytest.raises(ValueError,match='inside'):
        validate_box([30,30,10,10],(32,32))


def test_suggestions_are_not_review_decisions_and_no_stencil_has_no_suggestion():
    labels=np.zeros((100,100),np.uint8);labels[30:60,25:55]=1
    assert proposed_region(labels,1,np.eye(3),(100,100))==(25,30,30,30)
    assert proposed_region(labels,2,np.eye(3),(100,100)) is None


def test_only_explicitly_approved_regions_are_inspected():
    image=np.full((300,300,3),90,np.uint8);labels=np.zeros((300,300),np.uint8)
    cv2.circle(labels,(150,150),40,1,-1)
    cv2.circle(image,(150,150),40,(180,180,180),-1)
    cv2.circle(image,(150,150),25,(40,40,40),-1)
    cv2.line(image,(135,150),(165,150),(220,220,220),3)
    entries=[{'StencilValue':1,'Name':'part'},{'StencilValue':2,'Name':'no stencil'}]
    quality={'valid':True,'heldout_p90_reference_px':0}
    candidate={'1':{'decision':'skipped','reviewed':False,'present':False}}
    table,_,_=inspect_assisted(image,labels,entries,image,image,np.eye(3),quality,candidate)
    assert table.status.tolist()==['uncertain','not_observable']
    approved={'1':{'decision':'approved','reviewed':True,'present':True,'reference_box':[110,110,81,81]}}
    table,_,_=inspect_assisted(image,labels,entries,image,image,np.eye(3),quality,approved)
    assert table.status.tolist()==['present','not_observable']
    changed=image.copy();changed[labels==1]=90
    table,_,_=inspect_assisted(image,labels,entries,image,changed,np.eye(3),quality,approved)
    assert table.status.iloc[0]=='appearance_absent'
    assert table.physical_absence.iloc[0]=='not determined'
    failed,_,_=inspect_assisted(image,labels,entries,image,image,None,{'valid':False},approved)
    assert failed.status.iloc[0]=='uncertain'


def test_batch_requires_each_component_decision(tmp_path):
    from src.assisted_batch import run_reviewed_batch
    profile={'calibration':{'fit':[],'check':[]},'regions':{}}
    with pytest.raises(ValueError,match='Review or skip every component'):
        run_reviewed_batch(profile,inputs(),[tmp_path/'target.png'],tmp_path/'out')
    profile['regions']={'1':{'decision':'approved','reviewed':False,'present':True,'reference_box':[4,4,20,20]}}
    with pytest.raises(ValueError,match='valid operator approval'):
        run_reviewed_batch(profile,inputs(),[tmp_path/'target.png'],tmp_path/'out')


def test_reviewed_batch_creates_readable_reports_and_images(tmp_path,monkeypatch):
    import json
    import src.profile_engine as engine
    from src.assisted_batch import run_reviewed_batch
    files=inputs();target=tmp_path/'target.png';target.write_bytes(files['reference'])
    profile={'calibration':{'fit':[],'check':[]},
             'regions':{'1':{'decision':'approved','reviewed':True,'present':True,'reference_box':[4,4,20,20]}}}
    monkeypatch.setattr(engine,'photo_registration',lambda *args:(np.eye(3),{'valid':True,'heldout_p90_reference_px':0},None))
    out=tmp_path/'out'; table=run_reviewed_batch(profile,files,[target],out)
    assert len(table)==1 and table.status.iloc[0]=='uncertain'
    assert json.loads((out/'001_report.json').read_text())['components'][0]['stencil']==1
    assert cv2.imread(str(out/'001_cad.png')) is not None and cv2.imread(str(out/'001_target.png')) is not None
    assert (out/'001_components.csv').is_file() and (out/'batch.csv').is_file()
