import cv2
import numpy as np

from src.direct_recognition_experiment import (
    assign_candidates, edge_support, reference_retrieve, retrieve,
    segment_candidate, templates,
)


def test_original_component_mask_is_exported_and_empty_id_is_not_invented(tmp_path):
    labels=np.zeros((100,100),np.uint8)
    labels[20:45,25:50]=1
    labels[90,90]=1
    cad=np.zeros((100,100,3),np.uint8)
    items=templates(cad,labels,[{'StencilValue':1,'Name':'part'},{'StencilValue':2,'Name':'hidden'}],tmp_path)
    assert items[0]['raw_pixels']==626 and items[1]['raw_pixels']==0
    exported=cv2.imread(str(tmp_path/'001'/'mask.png'),cv2.IMREAD_GRAYSCALE)
    assert int((exported>0).sum())==626
    assert items[1]['mask'] is None and not (tmp_path/'002').exists()


def test_direct_search_retrieves_a_visible_synthetic_shape():
    photo=np.zeros((200,200,3),np.uint8)
    cv2.rectangle(photo,(80,85),(119,124),(255,255,255),2)
    mask=np.ones((40,40),np.uint8)
    support,scale=edge_support(photo)
    peaks=retrieve(mask,photo.shape,support,scale)
    assert peaks and min(np.hypot(p['box'][0]-80,p['box'][1]-85) for p in peaks)<12


def test_one_to_one_assignment_and_unmatched_option():
    a={'group':'compact','candidates':[{'box':(10,10,20,20),'score':.9}]}
    b={'group':'compact','candidates':[{'box':(10,10,20,20),'score':.8}]}
    assign_candidates([a,b])
    assert sum(row['assignment_slot'] is not None for row in (a,b))==1
    assert a['assignment_slot']==0 and b['assignment_slot'] is None


def test_reference_retrieval_and_box_segmentation_are_proposals():
    rng=np.random.default_rng(9)
    reference=rng.integers(0,255,(100,100,3),dtype=np.uint8)
    target=reference.copy()
    peaks=reference_retrieve(reference,target,(30,30,25,25))
    assert peaks and peaks[0]['score']>.99
    assert np.linalg.norm(np.array(peaks[0]['box'][:2])-[30,30])<2
    segmented=segment_candidate(target,peaks[0]['box'])
    assert segmented is not None and segmented[0].shape[:2]==segmented[1].shape
