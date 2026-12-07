import io
import json
import numpy as np
import pytest
from PIL import Image
from src.profiles import save_profile, load_profile, list_profiles


def inputs():
    def png(array):
        result=io.BytesIO(); Image.fromarray(array).save(result,format='PNG'); return result.getvalue()
    rgb=png(np.zeros((32,32,3),np.uint8))
    mask=np.zeros((32,32),np.uint8); mask[4:24,4:24]=1
    return {'cad':rgb,'reference':rgb,'mask':png(mask),'mapping':json.dumps({'components':[{'id':1,'name':'part'}]}).encode()}


def test_profile_save_load_integrity_and_immutability(tmp_path):
    files=inputs(); cal={'fit':[], 'check':[], 'independent_reviewed':False}
    first=save_profile(tmp_path,'assembly',files,cal,{'1':{'dx':2,'dy':-1,'present':True,'reviewed':True}})
    second=save_profile(tmp_path,'assembly',files,cal,{})
    assert first != second and len(list_profiles(tmp_path)) == 2
    profile,loaded=load_profile(tmp_path,first)
    assert loaded == files and profile['regions']['1']['dx'] == 2
    (tmp_path/first/'mask.bin').write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='integrity'): load_profile(tmp_path,first)


def test_profile_rejects_unknown_component_and_path_escape(tmp_path):
    with pytest.raises(ValueError,match='unknown'): save_profile(tmp_path,'assembly',inputs(),{}, {'999':{}})
    with pytest.raises(ValueError,match='profile ID'): load_profile(tmp_path,'../outside')


def test_profile_saves_and_checks_reviewed_empty_exemplar(tmp_path):
    files=inputs(); files['empty:1']=files['reference']
    region={'1':{'dx':0,'dy':0,'reviewed':True,'present':True,'empty_reviewed':True}}
    identifier=save_profile(tmp_path,'assembly',files,{},region)
    _,loaded=load_profile(tmp_path,identifier)
    assert loaded['empty:1']==files['empty:1']
    (tmp_path/identifier/'empty_1.bin').write_bytes(b'tamper')
    with pytest.raises(ValueError,match='empty-example integrity'): load_profile(tmp_path,identifier)
