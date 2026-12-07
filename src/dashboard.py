"""Session-scoped Streamlit assessment interface."""
from __future__ import annotations

import copy
import hashlib
import io
import json
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.custom_input import MAX_BYTES, MAX_PIXELS, load_custom_bytes, load_photo_bytes
from src.dataset import discover
from src.profile_engine import inspect_profile, prepare_profile
from src.synthetic_demo import synthetic_demo
from src.assisted_ui import review_component
from src.profiles import list_profiles, load_profile, save_profile

PROFILE_ROOT = Path('profiles')


@st.cache_data(max_entries=1, show_spinner=False)
def _synthetic_inputs():
    # Only generated, non-user data is shared in Streamlit's process cache.
    return synthetic_demo()


def _fingerprint(files):
    digest = hashlib.sha256()
    for key in ('cad', 'mask', 'mapping', 'reference'):
        digest.update(hashlib.sha256(files[key]).digest())
    return digest.hexdigest()


def _empty_profile():
    return {'calibration': {'fit': [], 'check': [], 'reviewer': '', 'independent_reviewed': False}, 'regions': {}}


def _rows(pairs):
    return pd.DataFrame([{'CAD x': p['cad'][0], 'CAD y': p['cad'][1],
                          'Reference x': p['real'][0], 'Reference y': p['real'][1]} for p in pairs],
                        columns=['CAD x', 'CAD y', 'Reference x', 'Reference y']).astype(float)


def _pairs(frame):
    if frame.isna().any().any():
        raise ValueError('Every landmark row requires four coordinates.')
    return [{'cad': [float(row[0]), float(row[1])], 'real': [float(row[2]), float(row[3])]}
            for row in frame.itertuples(index=False, name=None)]


def _png(image):
    ok, result = cv2.imencode('.png', image)
    if not ok:
        raise ValueError('Could not encode the overlay.')
    return result.tobytes()


def _validate_preview(content):
    if len(content)>MAX_BYTES:
        raise ValueError('Image exceeds the 50 MiB limit.')
    try:
        with Image.open(io.BytesIO(content)) as image:
            if image.format not in ('PNG','JPEG','BMP'):
                raise ValueError('Unsupported image format.')
            if image.width*image.height>MAX_PIXELS:
                raise ValueError('Image exceeds the 40-million-pixel limit.')
            image.verify()
    except (UnidentifiedImageError,OSError,Image.DecompressionBombError) as exc:
        raise ValueError('Could not decode image.') from exc


def _picture(image, title):
    st.image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), caption=title,
             alt=f'{title} for the selected inspection', width='stretch')


def _activate(files, target, name, initial_profile, synthetic=False):
    identity = hashlib.sha256((name + ':' + str(synthetic) + ':' + _fingerprint(files)).encode()).hexdigest()
    active = st.session_state.get('active_assembly')
    if not active or active['identity'] != identity:
        st.session_state['active_assembly'] = {'identity': identity, 'files': dict(files),
            'profile': copy.deepcopy(initial_profile), 'name': name, 'synthetic': synthetic}
        st.session_state.pop('assessment_result', None)
    active = st.session_state['active_assembly']
    # Changing the target invalidates the previous inspection but preserves calibration.
    target_hash = hashlib.sha256(target).hexdigest()
    if active.get('target_hash') != target_hash:
        st.session_state.pop('assessment_result', None)
    active['target'], active['target_hash'] = target, target_hash
    return active


def _inputs():
    datasets = discover(Path('data')) if Path('data').exists() else []
    choices = ['Synthetic demo', *[f'Local dataset: {d.directory}' for d in datasets], 'Upload assembly']
    source = st.selectbox('Dataset', choices, key='input_source', persist_state='session')
    if source == 'Synthetic demo':
        st.info('Generated example with known geometry and a deliberately empty site. This is not the assessment dataset.')
        files, profile, target = _synthetic_inputs()
        return _activate(files, target, source, profile, synthetic=True)
    if source == 'Upload assembly':
        with st.container(border=True):
            st.caption('Files remain in this session across sections. Use Reset session to clear them.')
            a, b, c = st.columns(3)
            cad = a.file_uploader('CAD image', type=['png','jpg','jpeg','bmp'], key='up_cad', max_upload_size=50, on_change=_upload_changed, args=('up_cad','cad'))
            mask = b.file_uploader('Segmentation mask', type=['png','bmp'], key='up_mask', max_upload_size=50, on_change=_upload_changed, args=('up_mask','mask'))
            mapping = c.file_uploader('Mapping JSON', type=['json'], key='up_mapping', max_upload_size=1, on_change=_upload_changed, args=('up_mapping','mapping'))
            a, b = st.columns(2)
            reference = a.file_uploader('Reference photograph', type=['png','jpg','jpeg','bmp'], key='up_reference', max_upload_size=50, on_change=_upload_changed, args=('up_reference','reference'))
            target = b.file_uploader('Test photograph', type=['png','jpg','jpeg','bmp'], key='up_target', max_upload_size=50, on_change=_upload_changed, args=('up_target','target'))
        cache=st.session_state.setdefault('upload_cache',{})
        for key,item in [('cad',cad),('mask',mask),('mapping',mapping),('reference',reference),('target',target)]:
            if item is not None: cache[key]=item.getvalue()
        if not all(key in cache for key in ('cad','mask','mapping','reference','target')):
            st.session_state.pop('active_assembly', None)
            st.session_state.pop('assessment_result', None)
            st.info('Upload all five files to configure an inspection.')
            return None
        files = {key:cache[key] for key in ('cad','mask','mapping','reference')}
        return _activate(files, cache['target'], source, _empty_profile())
    dataset = datasets[choices.index(source)-1]
    if dataset.warning:
        st.warning(dataset.warning)
    a,b = st.columns(2)
    reference = a.selectbox('Reference photograph', dataset.images, format_func=lambda p:p.name, key='local_reference',persist_state='session')
    target = b.selectbox('Test photograph', dataset.images, format_func=lambda p:p.name, key='local_target',persist_state='session')
    files = {'cad':dataset.cad.read_bytes(), 'mask':dataset.mask.read_bytes(),
             'mapping':dataset.mapping.read_bytes(), 'reference':reference.read_bytes()}
    return _activate(files, target.read_bytes(), source, _empty_profile())


def _upload_changed(widget_key, file_key):
    cache=st.session_state.setdefault('upload_cache',{})
    uploaded=st.session_state.get(widget_key)
    if uploaded is None: cache.pop(file_key,None)
    else: cache[file_key]=uploaded.getvalue()


def _run(active, visible):
    progress = st.progress(5, text='Validating assembly inputs')
    start = time.perf_counter()
    prepared = prepare_profile(active['profile'], active['files'])
    progress.progress(35, text='Registering reference and target photographs')
    result = inspect_profile(prepared, active['target'], visible)
    progress.progress(90, text='Preparing component evidence')
    result.update(duration=time.perf_counter()-start, calibration=prepared['quality'],
                  empty_status=prepared['empty_status'], name=active['name'],
                  target_hash=active['target_hash'], synthetic=active['synthetic'], visible=tuple(sorted(visible)))
    st.session_state['assessment_result'] = result
    progress.progress(100, text='Inspection complete')


def _with_labels(image, table, mask, H=None, P=None):
    out = image.copy()
    scale = max(.45, min(image.shape[:2]) / 1600)
    for row in table.itertuples():
        if H is None:
            moments=cv2.moments((mask == int(row.stencil)).astype(np.uint8), binaryImage=True)
            if not moments['m00']: continue
            point = np.float32([[[moments['m10']/moments['m00'], moments['m01']/moments['m00']]]])
        else:
            if not isinstance(row.reference_bbox_xywh, str) or P is None: continue
            x,y,w,h = (int(v) for v in row.reference_bbox_xywh.split(','))
            point = cv2.perspectiveTransform(np.float32([[[x+w/2,y+h/2]]]), P)
        if not np.isfinite(point).all(): continue
        x,y = (int(v) for v in point.reshape(2))
        if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
            cv2.putText(out, str(row.stencil), (x,y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0,0,0), 3, cv2.LINE_AA)
            cv2.putText(out, str(row.stencil), (x,y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255,255,255), 1, cv2.LINE_AA)
    return out


def _crop(image, zoom, x, y):
    h,w = image.shape[:2]
    cw,ch = max(1, round(w/zoom)), max(1, round(h/zoom))
    left = round((w-cw)*x/100); top = round((h-ch)*y/100)
    return image[top:top+ch, left:left+cw]


def _summary(result):
    counts = result['table'].status.value_counts()
    cols = st.columns(7)
    for col, label, value in zip(cols,
        ['Components', 'Present', 'Absent appearance', 'Uncertain', 'Not observable', 'Duration', 'Inspection'],
        [len(result['table']), int(counts.get('present',0)), int(counts.get('missing',0)+counts.get('appearance_absent',0)),
         int(counts.get('uncertain',0)), int(counts.get('not_observable',0)), f"{result['duration']:.2f} s",
         'Review required']):
        col.metric(label, value, border=True)


def _report(result):
    payload={'assembly':result['name'], 'synthetic':result['synthetic'], 'duration_seconds':result['duration'],
             'calibration':result['calibration'], 'photo_registration':result['quality'],
             'components':json.loads(result['table'].to_json(orient='records'))}
    return json.dumps(payload,indent=2,allow_nan=False).encode('utf-8')


def _render_results(result, active):
    _summary(result)
    if not result['calibration'].get('valid'):
        st.warning('Global CAD-to-reference calibration is unverified. Local results are provisional and need individual review.')
    if not result['quality'].get('valid'):
        st.warning('Reference-to-target registration failed. Do not interpret projected outlines as component locations.')
    st.caption('Green: present appearance · Red dashed: absent appearance or exemplar match · Amber: uncertain. Not observable: no stencil pixels in the supplied CAD view; no location is drawn. Physical absence is not established.')
    a,b,c,d = st.columns(4)
    display = a.radio('Image view', ['Annotated','Original'], horizontal=True, key='image_view')
    opacity = b.slider('Overlay opacity', 0, 100, 100, key='opacity')
    labels_on = c.checkbox('Show component IDs', value=True, key='show_ids')
    zoom = d.slider('Zoom', 1.0, 4.0, 1.0, 0.5, key='zoom')
    x=y=50
    if zoom > 1:
        a,b=st.columns(2)
        x=a.slider('Pan horizontally',0,100,50,key='pan_x')
        y=b.slider('Pan vertically',0,100,50,key='pan_y')
    cad,mask,_,_ = load_custom_bytes(active['files']['cad'],active['files']['mask'],active['files']['mapping'],active['files']['reference'])
    target=load_photo_bytes(active['target'])
    cad_annotated=cv2.addWeighted(result['cad'], opacity/100., cad, 1-opacity/100., 0)
    real_annotated=cv2.addWeighted(result['real'], opacity/100., target, 1-opacity/100., 0)
    if labels_on and display == 'Annotated':
        cad_annotated=_with_labels(cad_annotated,result['table'],mask)
        real_annotated=_with_labels(real_annotated,result['table'],mask,H=True,P=result['transform'])
    a,b=st.columns(2)
    with a: _picture(_crop(cad_annotated if display=='Annotated' else cad,zoom,x,y),'CAD view')
    with b: _picture(_crop(real_annotated if display=='Annotated' else target,zoom,x,y),'Inspection photograph')
    st.caption('Zoom and pan affect the view only. Downloads contain full-size annotated images.')
    csv=result['table'].to_csv(index=False).encode('utf-8')
    a,b,c,d=st.columns(4)
    a.download_button('CAD PNG',_png(cad_annotated),'cad_annotated.png','image/png',icon=':material/download:',width='stretch')
    b.download_button('Photo PNG',_png(real_annotated),'photo_annotated.png','image/png',icon=':material/download:',width='stretch')
    c.download_button('CSV report',csv,'inspection.csv','text/csv',icon=':material/download:',width='stretch')
    d.download_button('JSON report',_report(result),'inspection.json','application/json',icon=':material/download:',width='stretch')


def workspace():
    st.header('Inspection workspace', anchor=False)
    st.caption('Configure an assembly, inspect a photograph, and review the evidence.')
    try:
        active = _inputs()
        if not active: return
        _validate_preview(active['files']['cad'])
        _validate_preview(active['target'])
        left,right=st.columns(2)
        left.image(active['files']['cad'],caption='CAD input',alt='CAD input image',width='stretch')
        right.image(active['target'],caption='Test photograph',alt='Target photograph to be inspected',width='stretch')
        if active['synthetic']:
            visible = [1,2,3]
            st.caption('Synthetic visibility and empty-site exemplar are known from the generated scene.')
        else:
            visible = st.multiselect('Components manually confirmed visible in this test photograph',
                sorted(int(k) for k,v in active['profile']['regions'].items() if v.get('reviewed') and v.get('present')),
                key='workspace_visible_'+active['identity'][:8]+'_'+active['target_hash'][:8],
                help='Only check components whose location you have inspected in this specific photograph.')
        a,b=st.columns([2,1])
        run = a.button('Run inspection',type='primary',icon=':material/play_arrow:',width='stretch',key='run_inspection')
        b.button('Reset session',icon=':material/restart_alt:',on_click=st.session_state.clear,width='stretch',key='reset')
        if run: _run(active,visible)
        result=st.session_state.get('assessment_result')
        if result and result['visible'] != tuple(sorted(visible)):
            st.session_state.pop('assessment_result',None)
            result=None
            st.info('Visibility selection changed. Run the inspection again.')
        if result: _render_results(result,active)
    except (ValueError, OSError, cv2.error, json.JSONDecodeError) as exc:
        st.error(f'Inspection failed: {exc}')


def analysis():
    st.header('Component analysis',anchor=False)
    result=st.session_state.get('assessment_result'); active=st.session_state.get('active_assembly')
    if not result or not active:
        st.info('Run an inspection in the workspace to see component evidence.'); return
    _summary(result)
    table=result['table']
    a,b,c=st.columns([2,2,1])
    search=a.text_input('Search components',key='component_search')
    statuses=b.multiselect('Status filter',['present','appearance_absent','missing','uncertain','not_observable'],default=['present','appearance_absent','missing','uncertain','not_observable'],key='component_status')
    sort=c.selectbox('Sort by',['ID','Name','Status'],key='component_sort')
    filtered=table[table.status.isin(statuses) & table.component.str.contains(search,case=False,regex=False)]
    filtered=filtered.sort_values({'ID':'stencil','Name':'component','Status':'status'}[sort])
    st.dataframe(filtered,hide_index=True,width='stretch',alt='Filtered component statuses and evidence')
    if not filtered.empty:
        component=st.selectbox('Component details',filtered.stencil.tolist(),
            format_func=lambda value:f"{value} · {table.loc[table.stencil==value,'component'].iloc[0]}",key='component_details')
        row=table.loc[table.stencil==component].iloc[0]
        st.json(json.loads(row.to_json()),expanded=False)
        if isinstance(row.reference_bbox_xywh,str) and result['transform'] is not None:
            x,y,w,h=(int(v) for v in row.reference_bbox_xywh.split(','))
            pts=cv2.perspectiveTransform(np.float32([[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]]),result['transform'])[0]
            if np.isfinite(pts).all():
                x,y,w,h=cv2.boundingRect(pts); pad=max(10,round(max(w,h)*.25)); img=result['real']
                crop=img[max(0,y-pad):min(img.shape[0],y+h+pad),max(0,x-pad):min(img.shape[1],x+w+pad)]
                if crop.size: _picture(crop,'Selected component detail')
    counts=table.status.value_counts().reindex(['present','appearance_absent','missing','uncertain','not_observable'],fill_value=0)
    st.subheader('Inspection distribution')
    st.bar_chart(counts,alt='Counts of present, absent appearance, exemplar-based missing, uncertain and not observable components')


def calibration_page():
    st.header('Calibration and diagnostics',anchor=False)
    active=st.session_state.get('active_assembly')
    if not active:
        st.info('Choose an assembly in the inspection workspace first.'); return
    try:
        files=active['files']; profile=active['profile']
        cad,labels,entries,reference=load_custom_bytes(files['cad'],files['mask'],files['mapping'],files['reference'])
        st.info('For visual component review, use the component selector below and scroll to Assisted component mapping. The landmark tables are optional for individually approved reference regions.')
        st.caption('Enter at least five fitting pairs and three separate held-out pairs in original-image pixels. Use points on the same plane.')
        a,b=st.columns(2)
        a.image(files['cad'],caption='CAD',alt='CAD calibration image',width='stretch')
        b.image(files['reference'],caption='Reference',alt='Reference calibration photograph',width='stretch')
        incoming=st.file_uploader('Optional calibration JSON',type=['json'],max_upload_size=1,key='cal_upload')
        if incoming and st.button('Load calibration JSON',key='load_cal'):
            data=json.loads(incoming.getvalue().decode('utf-8-sig'))
            if not isinstance(data,dict): raise ValueError('Calibration JSON must be an object.')
            # File-bound forms cannot be applied to a different assembly.
            for field,key in [('cad_sha256','cad'),('mask_sha256','mask'),('mapping_sha256','mapping'),('reference_sha256','reference')]:
                if field in data and data[field] != hashlib.sha256(files[key]).hexdigest():
                    raise ValueError(f'{field} does not match the active assembly.')
            if 'calibration' in data: data=data['calibration']
            if not isinstance(data,dict): raise ValueError('Calibration must be a JSON object.')
            try:
                _rows(data.get('fit',[])); _rows(data.get('check',[]))
            except (KeyError,TypeError,ValueError,IndexError) as exc:
                raise ValueError('Invalid calibration landmark pairs.') from exc
            profile['calibration']={key:data.get(key,default) for key,default in [('fit',[]),('check',[]),('reviewer',''),('independent_reviewed',False)]}
            st.session_state['cal_revision']=st.session_state.get('cal_revision',0)+1
            st.session_state.pop('assessment_result',None)
            st.rerun()
        revision=str(st.session_state.get('cal_revision',0))+'_'+active['identity'][:8]
        fit=st.data_editor(_rows(profile['calibration'].get('fit',[])),num_rows='dynamic',key='fit_'+revision,hide_index=True,alt='Editable fitting landmark pairs')
        check=st.data_editor(_rows(profile['calibration'].get('check',[])),num_rows='dynamic',key='check_'+revision,hide_index=True,alt='Editable held-out landmark pairs')
        reviewer=st.text_input('Independent reviewer',value=profile['calibration'].get('reviewer',''),key='reviewer_'+revision)
        reviewed=st.checkbox('A separate reviewer verified landmarks and boundaries',value=profile['calibration'].get('independent_reviewed',False),key='reviewed_'+revision)
        region_rows=[]
        for e in entries:
            value=int(e['StencilValue']); setting=profile['regions'].get(str(value),{})
            region_rows.append({'ID':value,'Component':e['Name'],'Reviewed':bool(setting.get('reviewed',False)),
                                'Present in reference':bool(setting.get('present',False)),
                                'Offset x':int(setting.get('dx',0)),'Offset y':int(setting.get('dy',0))})
        st.subheader('Component mapping review')
        regions=st.data_editor(pd.DataFrame(region_rows),hide_index=True,key='regions_'+revision,
             disabled=['ID','Component'],alt='Component review and reference-region offsets')
        selected=st.selectbox('Preview component',entries,format_func=lambda e:f"{e['StencilValue']} · {e['Name']}",key='cal_component')
        value=int(selected['StencilValue']); local=regions[regions['ID']==value].iloc[0]
        if st.button('Apply calibration to this session',type='primary',key='apply_cal'):
            profile['calibration']={'fit':_pairs(fit),'check':_pairs(check),'reviewer':reviewer,'independent_reviewed':reviewed}
            updated={}
            for _,r in regions.iterrows():
                key=str(int(r['ID'])); item=dict(profile['regions'].get(key,{}))
                item.update(dx=int(r['Offset x']),dy=int(r['Offset y']),reviewed=bool(r['Reviewed']),
                            present=bool(r['Present in reference']),empty_reviewed=bool(item.get('empty_reviewed',False)))
                if item.get('decision')=='approved' and not (item['reviewed'] and item['present']):
                    item['decision']='needs_review';item.pop('reference_box',None)
                updated[key]=item
            profile['regions']=updated
            st.session_state.pop('assessment_result',None)
            st.session_state.pop('assisted_batch_result',None)
            st.success('Calibration applied in this session. Inspect the quality and every component boundary.')
        prepared=prepare_profile(profile,files)
        st.json(prepared['quality'],expanded=False)
        if not prepared['quality'].get('valid'): st.warning('Global calibration is provisional. Component-local appearance results require review.')
        review_component(active,cad,labels,entries,reference,prepared['H'],selected)
        st.subheader('Reusable assembly profile')
        profile_name=st.text_input('Assembly profile name',value=profile.get('name',active['name']),key='assisted_profile_name')
        if st.button('Save assembly profile',key='assisted_save_profile'):
            identifier=save_profile(PROFILE_ROOT,profile_name,files,profile['calibration'],profile['regions'])
            st.success(f'Assembly profile saved: {identifier}. Review decisions remain separate from inspection results.')
        available=list_profiles(PROFILE_ROOT)
        if available:
            chosen_profile=st.selectbox('Saved profile to load',available,
                format_func=lambda p:f"{p['name']} ({p['id'][:8]})",key='assisted_load_choice')
            if st.button('Load saved profile for this assembly',key='assisted_load_profile'):
                saved,saved_files=load_profile(PROFILE_ROOT,chosen_profile['id'])
                if any(hashlib.sha256(saved_files[k]).digest()!=hashlib.sha256(files[k]).digest() for k in ('cad','mask','mapping','reference')):
                    raise ValueError('Saved profile does not match the active CAD, mask, mapping and reference files.')
                active['profile']=saved
                for k,v in saved_files.items():
                    if k.startswith('empty:'):files[k]=v
                st.session_state['cal_revision']=st.session_state.get('cal_revision',0)+1
                st.session_state.pop('assessment_result',None)
                st.session_state.pop('assisted_batch_result',None)
                st.rerun()
        if st.button('Run inspection on selected photograph',key='assisted_run_inspection'):
            _run(active,[1,2,3] if active['synthetic'] else [])
            st.session_state['assisted_show_result']=True
            st.success('Inspection complete. Results and exports are shown below.')
        if st.session_state.get('assisted_show_result') and st.session_state.get('assessment_result'):
            _render_results(st.session_state['assessment_result'],active)
        dataset=next((d for d in discover(Path('data')) if active['name']==f'Local dataset: {d.directory}'),None) if Path('data').exists() else None
        if dataset is not None:
            decisions=[profile['regions'].get(str(e['StencilValue']),{}).get('decision') for e in entries]
            complete=all(d in ('approved','rejected','skipped') for d in decisions) and 'approved' in decisions
            st.caption('After every component is approved, rejected or skipped, run the supplied photographs as a private local batch.')
            if st.button('Run all supplied photographs',key='assisted_run_batch',disabled=not complete):
                from src.assisted_batch import run_reviewed_batch
                output=Path('outputs')/('assisted_'+uuid.uuid4().hex[:12])
                with st.spinner('Inspecting supplied photographs with reviewed regions...'):
                    table=run_reviewed_batch(profile,files,dataset.images,output)
                st.session_state['assisted_batch_result']={'identity':active['identity'],'table':table,'output':str(output)}
            batch=st.session_state.get('assisted_batch_result')
            if batch and batch['identity']==active['identity']:
                st.success(f"Batch reports and annotated images saved under {batch['output']}.")
                st.dataframe(batch['table'],hide_index=True,alt='Component results for the supplied photographs')
        region=cv2.warpPerspective((labels==value).astype(np.uint8),prepared['H'],(reference.shape[1],reference.shape[0]),flags=cv2.INTER_NEAREST)
        region=cv2.warpAffine(region,np.float32([[1,0,int(local['Offset x'])],[0,1,int(local['Offset y'])]]),(reference.shape[1],reference.shape[0]),flags=cv2.INTER_NEAREST)
        preview=reference.copy(); contours,_=cv2.findContours(region,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(preview,contours,-1,(0,185,255),3)
        _picture(preview,'Proposed reference boundary')
        if region.any():
            x,y,w,h=cv2.boundingRect(region); pad=max(10,round(max(w,h)*.2))
            _picture(preview[max(0,y-pad):min(preview.shape[0],y+h+pad),max(0,x-pad):min(preview.shape[1],x+w+pad)],'Component boundary detail')
        empty=st.file_uploader('Optional independently reviewed empty-location photograph',type=['png','jpg','jpeg','bmp'],max_upload_size=50,key='empty_upload')
        empty_reviewed=st.checkbox('Empty location independently verified',key='empty_review')
        if st.button('Apply empty example to selected component',key='apply_empty'):
            if empty is None or not empty_reviewed: raise ValueError('Upload and independently review the empty-location photograph first.')
            load_photo_bytes(empty.getvalue())
            files['empty:'+str(value)]=empty.getvalue()
            profile['regions'].setdefault(str(value),{'dx':0,'dy':0,'reviewed':False,'present':False})['empty_reviewed']=True
            st.session_state.pop('assessment_result',None)
            st.success('Empty example saved in this session.')
        if st.session_state.get('assessment_result'):
            result=st.session_state['assessment_result']
            st.subheader('Most recent registration')
            st.json(result['quality'],expanded=False)
            if result['diagnostic'] is not None: _picture(result['diagnostic'],'Reference and target feature matches')
    except (ValueError, OSError, cv2.error, json.JSONDecodeError, TypeError) as exc:
        st.error(f'Calibration failed: {exc}')


def architecture():
    st.header('System architecture',anchor=False)
    path=Path(__file__).resolve().parents[1]/'docs'/'architecture.md'
    st.markdown(path.read_text(encoding='utf-8'))
