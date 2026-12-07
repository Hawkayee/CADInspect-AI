import numpy as np
import pandas as pd
from src.review_audit import create_sheets, rejection_category


def test_rejection_categories_distinguish_absence_fragmentation_and_mapping():
    assert rejection_category({'status':'uncertain','raw_pixels':0})=='visibility: no stencil pixels'
    assert rejection_category({'status':'uncertain','raw_pixels':40,'retained_fraction':1})=='fragmentation or too few stencil pixels'
    row={'status':'uncertain','raw_pixels':500,'retained_fraction':1,'reason':'Classification changes under an alternate initial proposal'}
    assert rejection_category(row)=='mapping sensitivity'
    row['status']='present'
    assert rejection_category(row)=='classified appearance'


def test_review_sheets_include_all_components_and_missing_masks(tmp_path):
    image=np.zeros((120,120,3),np.uint8); labels=np.zeros((120,120),np.uint8)
    labels[30:60,30:60]=1
    table=pd.DataFrame([{'id':1,'name':'visible','status':'present','raw_pixels':900,'retained_fraction':1.,'ref_bbox':'(30,30,30,30)','reason':'stable'},
                        {'id':2,'name':'hidden','status':'uncertain','raw_pixels':0,'retained_fraction':0.,'ref_bbox':None,'reason':'no mask'}])
    paths=create_sheets(table,image,labels,image,image,np.eye(3),np.eye(3),tmp_path/'sheets',per_page=1)
    assert len(paths)==2 and all(p.is_file() and p.stat().st_size>0 for p in paths)
