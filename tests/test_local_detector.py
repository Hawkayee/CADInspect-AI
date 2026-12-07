import cv2
import numpy as np
import pytest

from src.component_local import component_regions, local_boundary_match
from src.local_detector import build_local_model, inspect_local, review_table


def scene():
    image=np.full((300,300,3),90,np.uint8)
    labels=np.zeros((300,300),np.uint8)
    cv2.circle(labels,(150,150),40,1,-1)
    cv2.circle(image,(150,150),40,(180,180,180),-1)
    cv2.circle(image,(150,150),25,(40,40,40),-1)
    cv2.line(image,(135,150),(165,150),(220,220,220),3)
    return image,labels,[{'Name':'part','StencilValue':1}]


def run(image,labels,entries,target):
    return inspect_local(image,labels,entries,image,target,np.eye(3),np.eye(3),
                         {'valid':True,'heldout_p90_reference_px':0})[0].iloc[0]


def test_component_extraction_preserves_every_fragment():
    labels=np.zeros((100,100),np.uint8)
    labels[10:20,10:20]=4; labels[60:70,60:70]=4; labels[99,99]=4
    raw,groups,fragments=component_regions(labels,4)
    assert raw.sum()==201 and len(fragments)==3
    assert sorted(f['pixels'] for f in fragments)==[1,100,100]
    assert sum((groups==f['label']).sum() for f in fragments)==201


def test_spatial_grouping_preserves_original_pixels_without_filling_gaps():
    from src.component_local import spatially_supported_fragments
    raw=np.zeros((50,50),np.uint8)
    raw[15:25,10:16]=1; raw[15:25,17:23]=1
    grouped,fraction=spatially_supported_fragments(raw)
    assert fraction==1 and np.array_equal(raw,grouped)
    assert grouped[20,16]==0


def test_spatial_grouping_does_not_merge_far_apart_fragments():
    from src.component_local import spatially_supported_fragments
    raw=np.zeros((80,80),np.uint8)
    raw[10:20,10:20]=1; raw[60:70,60:70]=1
    grouped,fraction=spatially_supported_fragments(raw)
    assert fraction==.5 and grouped.sum()==100 and np.all(grouped<=raw)


def test_small_supported_component_is_kept_as_a_mapping_candidate():
    image=np.full((200,200,3),90,np.uint8)
    labels=np.zeros((200,200),np.uint8)
    labels[80:94,80:87]=5; labels[80:94,88:95]=5
    model=build_local_model(labels,[{'Name':'small washer','StencilValue':5}],image,np.eye(3))
    assert model[0]['raw_pixels']==196 and model[0]['retained_fraction']==1
    assert model[0]['region'] is not None
    assert np.array_equal(model[0]['region'],(labels==5).astype(np.uint8))
    assert model[0]['anchor'] is None  # a silhouette alone is not a classification


def test_no_stencil_is_not_observable_and_is_not_drawn():
    image,labels,entries=scene()
    entries.append({'Name':'no stencil','StencilValue':2})
    table,cad,target,_=inspect_local(image,labels,entries,image,image,np.eye(3),np.eye(3),
                                     {'valid':True,'heldout_p90_reference_px':0})
    row=table.iloc[1]
    assert row.status=='not_observable' and row.raw_pixels==0
    assert row.physical_absence=='not determined' and 'unknown' in row.reason


def test_detector_preserves_significant_disconnected_regions():
    image=np.full((300,300,3),90,np.uint8); labels=np.zeros((300,300),np.uint8)
    for center in [(110,150),(190,150)]:
        cv2.circle(labels,center,20,3,-1)
        cv2.circle(image,center,20,(180,180,180),-1)
    model=build_local_model(labels,[{'Name':'two regions','StencilValue':3}],image,np.eye(3))
    assert model[0]['retained_fraction']==1.
    assert model[0]['region'] is not None and model[0]['region'].sum()==(labels==3).sum()


def test_nested_association_is_invariant_to_mapping_order(monkeypatch):
    import src.local_detector as detector
    labels=np.zeros((220,220),np.uint8)
    labels[50:150,50:150]=1; labels[80:120,52:92]=2
    image=np.full((220,220,3),90,np.uint8)
    def match(region,reference):
        _,_,w,h=cv2.boundingRect(region)
        return ({'dx':25,'dy':0,'edge_support':.9,'median_support':.2,'peak_gap':.2,'search_radius':40,
                 'proposal_probes':[{'valid':True}]*4,'proposal_min_support':.9,
                 'proposal_max_shift_px':1,'minimum_dimension_px':min(w,h)}
                if w>80 and h>80 else None)
    monkeypatch.setattr(detector,'multiscale_boundary_match',match)
    entries=[{'Name':'outer','StencilValue':1},{'Name':'inner','StencilValue':2}]
    first=detector.build_local_model(labels,entries,image,np.eye(3))
    second=detector.build_local_model(labels,list(reversed(entries)),image,np.eye(3))
    assert {item['id']:item['anchor'] for item in first}=={1:1,2:1}
    assert {item['id']:item['anchor'] for item in second}=={1:1,2:1}


def test_local_mapping_finds_unique_contour_and_rejects_flat_reference():
    image,labels,_=scene()
    match=local_boundary_match(labels,image)
    assert match['dx']==0 and match['dy']==0 and match['edge_support']>.9
    assert local_boundary_match(labels,np.full_like(image,90)) is None


def test_outer_boundary_evidence_uses_surrounding_pixels():
    from src.component_local import region_evidence
    image=np.full((120,120,3),30,np.uint8); labels=np.zeros((120,120),np.uint8)
    labels[30:90,30:90]=1; image[30:90,30:90]=180
    evidence=region_evidence(image,image,labels)
    assert evidence['reference_shape_support']>.8


def test_large_solid_component_retains_edges_during_perturbation():
    from src.component_local import multiscale_boundary_match
    from src.local_detector import _strong_match
    image=np.full((1200,1200,3),30,np.uint8); region=np.zeros((1200,1200),np.uint8)
    region[200:1000,200:1000]=1; image[200:1000,200:1000]=150
    match=multiscale_boundary_match(region,image)
    assert match['working_scale']<1 and _strong_match(match)
    assert len([p for p in match['proposal_probes'] if p['valid']])==4


def test_present_and_visual_absence_are_not_physical_missing_claims():
    image,labels,entries=scene()
    present=run(image,labels,entries,image.copy())
    assert present.status=='present' and present.anchor==1
    empty=image.copy(); empty[labels==1]=90
    absent=run(image,labels,entries,empty)
    assert absent.status=='appearance_absent'
    assert absent.physical_absence=='not determined' and absent.visibility=='not established'
    assert 'occlusion' in absent.reason
    table,_,_,_=inspect_local(image,labels,entries,image,empty,np.eye(3),np.eye(3),
                              {'valid':True,'heldout_p90_reference_px':0})
    review=review_table(table)
    assert review.unreviewed_algorithm_suggestion.iloc[0]=='appearance_absent'
    assert review.reviewer_decision.iloc[0]=='' and review.reviewer_name.iloc[0]==''


def test_obvious_occlusion_and_weak_change_remain_uncertain():
    image,labels,entries=scene()
    occluded=image.copy(); occluded[labels==1]=0
    assert run(image,labels,entries,occluded).status=='uncertain'
    changed=image.copy(); changed[labels==1]=np.clip(changed[labels==1].astype(int)+30,0,255)
    assert run(image,labels,entries,changed).status=='uncertain'


def test_bounded_local_displacement_can_recover_stable_appearance():
    image,labels,entries=scene()
    target=cv2.warpAffine(image,np.float32([[1,0,3],[0,1,2]]),(300,300),borderValue=(90,90,90))
    row=run(image,labels,entries,target)
    assert row.status=='present' and row.target_local_correction_applied
    assert (row.local_shift_x,row.local_shift_y)==(3,2)
    assert row.shifted_ssim>.99


def test_repeated_nearby_edges_do_not_create_a_local_anchor():
    image=np.full((300,300,3),90,np.uint8); labels=np.zeros((300,300),np.uint8)
    cv2.circle(labels,(150,150),20,1,-1)
    for center in [(120,150),(180,150)]:
        cv2.circle(image,center,20,(180,180,180),-1)
        cv2.circle(image,center,10,(40,40,40),-1)
    entries=[{'Name':'part','StencilValue':1}]
    model=build_local_model(labels,entries,image,np.eye(3))
    assert model[0]['anchor'] is None


def test_unregistered_target_is_rejected():
    image,labels,entries=scene()
    with pytest.raises(ValueError,match='registration'):
        inspect_local(image,labels,entries,image,image,np.eye(3),None,{'valid':False})


def test_profile_engine_uses_local_mapping_when_global_is_unverified(monkeypatch):
    import src.profile_engine as engine
    image,labels,entries=scene()
    target=image.copy(); target[labels==1]=90
    monkeypatch.setattr(engine,'photo_registration',lambda *args:(np.eye(3),{'valid':True,'heldout_p90_reference_px':0},None))
    prepared={'reference':image,'roi':labels,'cad':image,'labels':labels,'entries':entries,
              'H':np.eye(3),'quality':{'valid':False}}
    ok,encoded=cv2.imencode('.png',target)
    assert ok
    result=engine.inspect_profile(prepared,encoded.tobytes())
    assert result['method']=='provisional component-local evidence'
    assert result['table'].status.iloc[0]=='appearance_absent'
    assert result['table'].stencil.iloc[0]==1
    assert result['table'].physical_absence.iloc[0]=='not determined'


def test_disagreeing_initial_proposals_suppress_decisions(monkeypatch):
    import copy
    import src.local_detector as detector
    image,labels,entries=scene()
    base=detector.build_local_model(labels,entries,image,np.eye(3))
    alternative=copy.deepcopy(base)
    alternative[0]['region']=cv2.warpAffine(alternative[0]['region'],np.float32([[1,0,20],[0,1,0]]),(300,300))
    monkeypatch.setattr(detector,'prepare_proposals',lambda *args:(base,alternative,'test alternate'))
    result=run(image,labels,entries,image.copy())
    assert result.status=='uncertain' and 'alternate initial proposal' in result.reason


def test_second_alternate_is_checked_even_when_first_agrees(monkeypatch):
    import copy
    import src.local_detector as detector
    image,labels,entries=scene()
    base=detector.build_local_model(labels,entries,image,np.eye(3))
    alternative=copy.deepcopy(base)
    alternative[0]['region']=cv2.warpAffine(alternative[0]['region'],np.float32([[1,0,20],[0,1,0]]),(300,300))
    monkeypatch.setattr(detector,'prepare_proposals',lambda *args:(base,base,'first agrees',[(alternative,'second disagrees')]))
    result=run(image,labels,entries,image.copy())
    assert result.status=='uncertain' and result.alternate_proposal=='second disagrees'
