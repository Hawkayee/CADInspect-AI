import numpy as np
import pytest
import cv2
from src.reference_inspection import calibration, compare_components, photo_registration


def test_photo_registration_on_identical_textured_image():
    rng = np.random.default_rng(10)
    image = rng.integers(0, 256, (240, 320, 3), dtype=np.uint8)
    roi = np.full((240, 320), 255, dtype=np.uint8)
    transform, quality, _ = photo_registration(image, image.copy(), roi)
    assert quality['valid'] and quality['inliers'] >= 12
    assert np.allclose(transform / transform[2,2], np.eye(3), atol=.02)


@pytest.mark.parametrize('transform',[
    np.float32([[1,0,7],[0,1,5]]),
    cv2.getRotationMatrix2D((160,120),3,.96),
])
def test_photo_registration_handles_synthetic_geometric_change(transform):
    image=np.random.default_rng(31).integers(0,256,(240,320,3),dtype=np.uint8)
    target=cv2.warpAffine(image,transform,(320,240))
    matrix,quality,_=photo_registration(image,target,np.full((240,320),255,dtype=np.uint8))
    assert quality['valid']
    points=np.float32([[[80,60],[160,120],[240,180]]])
    predicted=cv2.perspectiveTransform(points,matrix)
    expected=cv2.transform(points,transform)
    assert np.max(np.linalg.norm(predicted-expected,axis=2)) < 3


def test_photo_registration_handles_synthetic_perspective():
    image=np.random.default_rng(33).integers(0,256,(240,320,3),dtype=np.uint8)
    source=np.float32([[0,0],[319,0],[319,239],[0,239]])
    target_corners=np.float32([[5,3],[314,8],[318,233],[2,238]])
    expected=cv2.getPerspectiveTransform(source,target_corners)
    target=cv2.warpPerspective(image,expected,(320,240))
    transform,quality,_=photo_registration(image,target,np.full((240,320),255,np.uint8))
    assert quality['valid']
    points=np.float32([[[70,50],[160,120],[245,190]]])
    error=np.linalg.norm(cv2.perspectiveTransform(points,transform)-cv2.perspectiveTransform(points,expected),axis=2)
    assert error.max() < 3


def test_lighting_change_reports_evidence_without_forcing_missing():
    rng=np.random.default_rng(32)
    image=rng.integers(20,180,(120,120,3),dtype=np.uint8)
    brighter=np.clip(image.astype(np.int16)+30,0,255).astype(np.uint8)
    labels=np.zeros((120,120),np.uint8); labels[20:100,20:100]=1
    args=(image,labels,[{'Name':'part','StencilValue':1}],image,brighter,np.eye(3),{'valid':True,'check_max_error_px':0},np.eye(3),{'valid':True,'heldout_p90_reference_px':0})
    result,_,_=compare_components(*args,{1},automatic_visibility=True)
    assert result.status.iloc[0] != 'missing'
    assert np.isfinite(result.illumination_normalized_ssim.iloc[0])


def test_calibration_requires_independent_check_points():
    pts = [[10,10],[110,10],[110,110],[10,110],[60,60]]
    fit = [{'cad':p,'real':p} for p in pts]
    _, quality = calibration((120,120,3),(120,120,3),{'fit':fit})
    assert not quality['valid']
    checks = [{'cad':p,'real':p} for p in [[30,30],[90,30],[30,90]]]
    _, quality = calibration((120,120,3),(120,120,3),{'fit':fit,'check':checks,'reviewer':'test','independent_reviewed':True})
    assert quality['valid'] and quality['check_count'] == 3
    _, provisional = calibration((120,120,3),(120,120,3),{'fit':fit,'check':checks,'reviewer':'assistant','independent_reviewed':False})
    assert not provisional['valid']
    with pytest.raises(ValueError, match='separate'):
        calibration((120,120,3),(120,120,3),{'fit':fit,'check':[fit[0]]*3,'reviewer':'test'})


def test_missing_requires_empty_exemplar_and_user_visibility():
    rng=np.random.default_rng(11)
    reference=rng.integers(45,210,(128,128,3),dtype=np.uint8)
    labels=np.zeros((128,128),np.uint8); labels[40:80,40:80]=1
    empty=reference.copy(); empty[40:80,40:80]=75
    target=empty.copy(); target[2,2]=0  # separate sample, unchanged at component
    entries=[{'Name':'part','StencilValue':1}]
    common=(reference,labels,entries,reference,target,np.eye(3),{'valid':True,'check_max_error_px':0},np.eye(3),{'valid':True,'heldout_p90_reference_px':0})
    no_attestation,_,_=compare_components(*common,{1},empty_examples={1:empty},empty_errors={1:0})
    assert no_attestation.status.iloc[0] == 'uncertain'
    detected,_,overlay=compare_components(*common,{1},empty_examples={1:empty},empty_errors={1:0},visible_ids={1})
    assert detected.status.iloc[0] == 'missing'
    assert detected.empty_ssim.iloc[0] >= .95
    assert overlay[:,:,2].max() > 0
    no_example,_,_=compare_components(*common,{1},visible_ids={1})
    assert no_example.status.iloc[0] == 'uncertain'
    no_separation,_,_=compare_components(*common,{1},empty_examples={1:target},empty_errors={1:0},visible_ids={1})
    assert no_separation.status.iloc[0] == 'uncertain'


def test_occluder_not_matching_empty_exemplar_is_uncertain():
    rng=np.random.default_rng(17)
    reference=rng.integers(40,210,(128,128,3),dtype=np.uint8)
    labels=np.zeros((128,128),np.uint8); labels[40:80,40:80]=1
    empty=reference.copy(); empty[40:80,40:80]=75
    occluded=reference.copy(); occluded[40:80,40:80]=10
    args=(reference,labels,[{'Name':'part','StencilValue':1}],reference,occluded,np.eye(3),{'valid':True,'check_max_error_px':0},np.eye(3),{'valid':True,'heldout_p90_reference_px':0})
    result,_,_=compare_components(*args,{1},empty_examples={1:empty},empty_errors={1:0},visible_ids={1})
    assert result.status.iloc[0] == 'uncertain'


def test_unchanged_reference_needs_explicit_present_id():
    rng=np.random.default_rng(12)
    image=rng.integers(0,256,(100,100,3),dtype=np.uint8)
    labels=np.zeros((100,100),np.uint8); labels[20:60,20:60]=3
    args=(image,labels,[{'Name':'part','StencilValue':3}],image,image.copy(),np.eye(3),{'valid':True,'check_max_error_px':0},np.eye(3),{'valid':True,'heldout_p90_reference_px':0})
    absent,_,_=compare_components(*args)
    present,_,_=compare_components(*args,{3},visible_ids={3})
    assert absent.status.iloc[0]=='uncertain'
    assert present.status.iloc[0]=='present'
    automatic,_,_=compare_components(*args,{3},automatic_visibility=True)
    assert automatic.status.iloc[0]=='present'


def test_disconnected_regions_are_both_compared():
    rng=np.random.default_rng(13)
    image=rng.integers(0,256,(140,140,3),dtype=np.uint8)
    labels=np.zeros((140,140),np.uint8)
    labels[20:40,20:40]=4; labels[90:110,90:110]=4
    changed=image.copy(); changed[90:110,90:110]=0
    args=(image,labels,[{'Name':'part','StencilValue':4}],image,changed,np.eye(3),{'valid':True,'check_max_error_px':0},np.eye(3),{'valid':True,'heldout_p90_reference_px':0})
    table,_,_=compare_components(*args,{4},visible_ids={4})
    assert table.retained_mask_pixels.iloc[0] == 800
    assert table.status.iloc[0] == 'uncertain'


def test_out_of_view_location_not_classified():
    rng=np.random.default_rng(14)
    image=rng.integers(0,256,(100,100,3),dtype=np.uint8)
    labels=np.zeros((100,100),np.uint8); labels[20:60,20:60]=3
    H=np.array([[1.,0.,95.],[0.,1.,0.],[0.,0.,1.]])
    args=(image,labels,[{'Name':'part','StencilValue':3}],image,image.copy(),np.eye(3),{'valid':True,'check_max_error_px':0},H,{'valid':True,'heldout_p90_reference_px':0})
    result,_,_=compare_components(*args,{3},visible_ids={3})
    assert result.status.iloc[0]=='uncertain'
    assert result.target_coverage.iloc[0] < .98


def test_partial_reference_projection_is_not_classified():
    image=np.random.default_rng(18).integers(0,256,(100,100,3),dtype=np.uint8)
    labels=np.zeros((100,100),np.uint8); labels[20:60,20:60]=3
    shift=np.array([[1.,0.,-30.],[0.,1.,0.],[0.,0.,1.]])
    args=(image,labels,[{'Name':'part','StencilValue':3}],image,image.copy(),shift,{'valid':True,'check_max_error_px':0},np.eye(3),{'valid':True,'heldout_p90_reference_px':0})
    result,_,_=compare_components(*args,{3},visible_ids={3},automatic_visibility=True)
    assert result.status.iloc[0]=='uncertain'
    assert result.reference_boundary_coverage.iloc[0] < .99


def test_large_localization_error_prevents_decision():
    image=np.random.default_rng(15).integers(0,256,(100,100,3),dtype=np.uint8)
    labels=np.zeros((100,100),np.uint8); labels[20:60,20:60]=3
    args=(image,labels,[{'Name':'part','StencilValue':3}],image,image.copy(),np.eye(3),{'valid':True,'check_max_error_px':12},np.eye(3),{'valid':True,'heldout_p90_reference_px':0})
    result,_,_=compare_components(*args,{3},visible_ids={3})
    assert result.status.iloc[0]=='uncertain'


def test_overlapping_component_offsets_prevent_present():
    image=np.random.default_rng(42).integers(0,256,(140,140,3),dtype=np.uint8)
    labels=np.zeros((140,140),np.uint8); labels[20:50,20:50]=1; labels[20:50,70:100]=2
    entries=[{'Name':'one','StencilValue':1},{'Name':'two','StencilValue':2}]
    args=(image,labels,entries,image,image.copy(),np.eye(3),{'valid':True,'check_max_error_px':0},np.eye(3),{'valid':True,'heldout_p90_reference_px':0})
    result,_,_=compare_components(*args,{1,2},visible_ids={1,2},region_offsets={1:(50,0)})
    assert not (result.status == 'present').any()
