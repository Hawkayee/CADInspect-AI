"""Streamlit assembly calibration and reference-inspection workflows."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.calibration_widget import landmark_picker
from src.custom_input import load_custom_bytes, load_photo_bytes
from src.dataset import discover
from src.profiles import digest, list_profiles, load_profile, save_profile
from src.reference_inspection import calibration, compare_components, photo_registration, component_mask
from src.profile_engine import prepare_profile, inspect_profile

ROOT = Path('profiles')


def _empty_calibration():
    return {'fit':[], 'check':[], 'reviewer':'', 'independent_reviewed':False}


def _pairs_frame(pairs):
    return pd.DataFrame([{'cad_x':p['cad'][0],'cad_y':p['cad'][1],
                          'reference_x':p['real'][0],'reference_y':p['real'][1]} for p in pairs],
                        columns=['cad_x','cad_y','reference_x','reference_y']).astype(float)


def _pairs(frame):
    if frame.isna().any().any(): raise ValueError('All landmark coordinates are required')
    return [{'cad':[float(r.cad_x),float(r.cad_y)], 'real':[float(r.reference_x),float(r.reference_y)]}
            for r in frame.itertuples()]


def _inputs():
    mode=st.radio('Assembly inputs', ['Demo dataset','Upload files','Saved profile'], horizontal=True,key='assembly_mode')
    if mode == 'Demo dataset':
        datasets=discover(Path('data'))
        if not datasets: st.warning('No demo dataset found.'); return None
        ds=st.selectbox('Assembly dataset',datasets,format_func=lambda item:str(item.directory))
        ref=st.selectbox('Known-good reference photograph',ds.images,format_func=lambda item:item.name)
        if ds.warning: st.warning(ds.warning)
        return {'cad':ds.cad.read_bytes(),'mask':ds.mask.read_bytes(),'mapping':ds.mapping.read_bytes(),'reference':ref.read_bytes()}, None
    if mode == 'Upload files':
        a=st.file_uploader('CAD image',type=['png','jpg','jpeg','bmp'],key='profile_cad',max_upload_size=50)
        b=st.file_uploader('Stencil mask',type=['png','bmp'],key='profile_mask',max_upload_size=50)
        c=st.file_uploader('Component mapping',type=['json'],key='profile_mapping',max_upload_size=1)
        d=st.file_uploader('Known-good reference photograph',type=['png','jpg','jpeg','bmp'],key='profile_reference',max_upload_size=50)
        if not all((a,b,c,d)): st.info('Upload all four files to begin calibration.'); return None
        return {'cad':a.getvalue(),'mask':b.getvalue(),'mapping':c.getvalue(),'reference':d.getvalue()}, None
    profiles=list_profiles(ROOT)
    if not profiles: st.info('No saved profiles yet.'); return None
    selected=st.selectbox('Saved assembly profile',profiles,format_func=lambda p:f"{p['name']} ({p['id'][:8]})")
    profile,files=load_profile(ROOT,selected['id'])
    return files,profile


def calibration_page():
    st.header('Assembly calibration')
    st.caption('Choose landmarks on the same physical plane. Held-out checks must be different from fitting landmarks.')
    st.info('A reference photograph is not automatically known-good: verify every component and visibility before asserting review.')
    try:
        inputs=_inputs()
        if not inputs: return
        files,profile=inputs
        cad,labels,entries,reference=load_custom_bytes(files['cad'],files['mask'],files['mapping'],files['reference'])
        identity=':'.join(digest(files[k]) for k in ('cad','mask','mapping','reference')) + (profile['id'] if profile else '')
        widget_id=hashlib.sha256(identity.encode()).hexdigest()[:12]
        if st.session_state.get('profile_identity') != identity:
            st.session_state['profile_identity']=identity
            st.session_state['fit_pairs']=list(profile['calibration'].get('fit',[])) if profile else []
            st.session_state['check_pairs']=list(profile['calibration'].get('check',[])) if profile else []
            st.session_state['region_settings']=dict(profile.get('regions',{})) if profile else {}
            st.session_state['empty_inputs']={key:value for key,value in files.items() if key.startswith('empty:')}
            st.session_state['landmark_editor_revision']=0
        name=st.text_input('Assembly name',value=profile['name'] if profile else 'New assembly')
        stage=st.radio('Landmark type',['Fit','Held-out check'],horizontal=True)
        st.caption('Edit or delete rows in the tables, or click the CAD point followed by its corresponding reference point below.')
        editor_id=widget_id+'_'+str(st.session_state.landmark_editor_revision)
        st.subheader('Fitting landmarks')
        fit=st.data_editor(_pairs_frame(st.session_state.fit_pairs),num_rows='dynamic',key='fit_editor_'+editor_id,
                           hide_index=True,alt='Editable fitting landmark pairs')
        st.subheader('Held-out check landmarks')
        check=st.data_editor(_pairs_frame(st.session_state.check_pairs),num_rows='dynamic',key='check_editor_'+editor_id,
                             hide_index=True,alt='Editable held-out landmark pairs')
        fit_pairs,check_pairs=_pairs(fit),_pairs(check)
        picked=landmark_picker(cad,reference,fit_pairs+check_pairs,key='profile_picker_'+widget_id)
        if picked.pair:
            (fit_pairs if stage=='Fit' else check_pairs).append(dict(picked.pair))
            st.session_state['fit_pairs']=fit_pairs; st.session_state['check_pairs']=check_pairs
            st.session_state['landmark_editor_revision']+=1
            st.rerun()
        reviewer=st.text_input('Independent reviewer name',value=profile['calibration'].get('reviewer','') if profile else '')
        reviewed=st.checkbox('A separate person reviewed the held-out points and component mappings',value=False)
        cal={'fit':fit_pairs,'check':check_pairs,'reviewer':reviewer,'independent_reviewed':reviewed}
        try:
            H,quality=calibration(cad.shape,reference.shape,cal)
            st.json(quality,expanded=False)
            if not quality['valid']: st.warning('Calibration is provisional; present/missing decisions remain disabled.')
        except (ValueError,cv2.error) as exc:
            H=np.diag([reference.shape[1]/cad.shape[1],reference.shape[0]/cad.shape[0],1.])
            quality={'valid':False,'reason':str(exc)}
            st.info(f'Add valid landmark pairs to calibrate: {exc}')
        chosen=st.selectbox('Review component',entries,format_func=lambda e:f"{e['StencilValue']} — {e['Name']}")
        value=int(chosen['StencilValue']); current=st.session_state.region_settings.get(str(value),{})
        dx=st.number_input('Reference horizontal adjustment (pixels)',value=int(current.get('dx',0)),step=1,key=f'dx_{widget_id}_{value}')
        dy=st.number_input('Reference vertical adjustment (pixels)',value=int(current.get('dy',0)),step=1,key=f'dy_{widget_id}_{value}')
        region_reviewed=st.checkbox('Component region independently reviewed',value=bool(current.get('reviewed',False)),key=f'region_reviewed_{widget_id}_{value}')
        present=st.checkbox('Component is visibly present in the reference',value=bool(current.get('present',False)),key=f'region_present_{widget_id}_{value}')
        example=st.file_uploader('Optional empty-location reference photograph',type=['png','jpg','jpeg','bmp'],key=f'empty_{widget_id}_{value}',max_upload_size=50)
        empty_reviewed=st.checkbox('Empty-location photograph independently reviewed',value=bool(current.get('empty_reviewed',False)),key=f'empty_reviewed_{widget_id}_{value}')
        clean_mask,raw_count=component_mask(labels,value)
        retained=int(clean_mask.sum())
        st.caption(f'Stencil pixels: {raw_count}; retained in preview: {retained}. Disconnected substantial regions are retained; small fragments need review.')
        mask=cv2.warpPerspective(clean_mask,H,(reference.shape[1],reference.shape[0]),flags=cv2.INTER_NEAREST)
        mask=cv2.warpAffine(mask,np.float32([[1,0,dx],[0,1,dy]]),(reference.shape[1],reference.shape[0]),flags=cv2.INTER_NEAREST)
        preview=reference.copy(); contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(preview,contours,-1,(0,185,255),3)
        st.image(cv2.cvtColor(preview,cv2.COLOR_BGR2RGB),caption='Proposed reference region — check before marking reviewed',
                 alt='Reference photograph showing the proposed component boundary')
        if mask.any():
            x,y,w,h=cv2.boundingRect(mask); margin=max(10,round(max(w,h)*.15))
            crop=preview[max(0,y-margin):min(preview.shape[0],y+h+margin),max(0,x-margin):min(preview.shape[1],x+w+margin)]
            st.image(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB),caption='Component detail',alt='Zoomed proposed component boundary')
        if st.button('Save component region'):
            if example is not None: st.session_state.empty_inputs['empty:'+str(value)]=example.getvalue()
            if empty_reviewed and 'empty:'+str(value) not in st.session_state.empty_inputs:
                raise ValueError('Upload an empty-location photograph before marking it reviewed')
            st.session_state.region_settings[str(value)]={'dx':int(dx),'dy':int(dy),'reviewed':region_reviewed,'present':present,'empty_reviewed':empty_reviewed}
            st.success('Region setting saved in this session. Save a profile to persist it.')
        if st.button('Save new assembly profile',type='primary'):
            to_save={key:files[key] for key in ('cad','mask','mapping','reference')}
            to_save.update(st.session_state.empty_inputs)
            profile_id=save_profile(ROOT,name,to_save,cal,st.session_state.region_settings)
            st.success(f'Profile saved: {profile_id}. It is a new immutable snapshot.')
    except (ValueError,OSError,cv2.error,json.JSONDecodeError) as exc:
        st.error(f'Calibration failed: {exc}')


def inspection_page():
    st.header('Reference inspection')
    st.caption('Photo comparisons require a reviewed calibration. Changed appearance alone is not proof of absence.')
    try:
        profiles=list_profiles(ROOT)
        if not profiles: st.info('Create an assembly profile in Assembly calibration first.'); return
        selected=st.selectbox('Assembly profile',profiles,format_func=lambda p:f"{p['name']} ({p['id'][:8]})")
        profile,files=load_profile(ROOT,selected['id'])
        prepared=prepare_profile(profile,files)
        entries,quality=prepared['entries'],prepared['quality']
        st.write('Calibration:',quality)
        if not quality['valid']: st.warning('Profile is provisional; locally supported appearance results require review.')
        targets=st.file_uploader('Inspection photographs (up to 5)',type=['png','jpg','jpeg','bmp'],accept_multiple_files=True,max_upload_size=50)
        if len(targets)>5: st.error('Choose at most five images per batch.'); return
        reviewed_ids=prepared['reviewed']
        visible=st.multiselect('Components confirmed visible in every selected photograph',sorted(reviewed_ids),
                               format_func=lambda i:next(e['Name'] for e in entries if e['StencilValue']==i))
        st.caption('Stable appearance can support experimental automatic presence. Select visibility only for components you checked in every target; missing decisions also require a reviewed, separately registered empty exemplar.')
        if prepared['empty_status']: st.write('Empty exemplar checks:',prepared['empty_status'])
        identity=(profile['id'],tuple(digest(f.getvalue()) for f in targets),tuple(sorted(visible)))
        if st.button('Run reference inspection',type='primary'):
            st.session_state.pop('reference_results',None); st.session_state.pop('reference_identity',None)
            if not targets: raise ValueError('Upload at least one inspection photograph')
            results=[]
            with st.spinner('Registering and comparing photographs...'):
                for item in targets:
                    result=inspect_profile(prepared,item.getvalue(),visible)
                    result['name']=item.name
                    results.append(result)
            st.session_state['reference_results']=results; st.session_state['reference_identity']=identity
        results=st.session_state.get('reference_results') if st.session_state.get('reference_identity')==identity else None
        if results:
            which=st.selectbox('Inspection result',range(len(results)),format_func=lambda i:results[i]['name'])
            result=results[which]; st.write('Photo registration:',result['quality'])
            counts=result['table'].status.value_counts()
            a,b,c,d=st.columns(4); a.metric('Present',int(counts.get('present',0))); b.metric('Absent appearance',int(counts.get('missing',0)+counts.get('appearance_absent',0))); c.metric('Uncertain',int(counts.get('uncertain',0))); d.metric('Not observable',int(counts.get('not_observable',0)))
            status=st.multiselect('Filter by status',sorted(result['table'].status.unique()),default=sorted(result['table'].status.unique()))
            st.dataframe(result['table'][result['table'].status.isin(status)],hide_index=True,alt='Component inspection results and evidence')
            left,right=st.columns(2)
            left.image(cv2.cvtColor(result['cad'],cv2.COLOR_BGR2RGB),caption='CAD',alt='CAD component status overlays')
            right.image(cv2.cvtColor(result['real'],cv2.COLOR_BGR2RGB),caption='Target',alt='Inspection photograph with component overlays')
            component=st.selectbox('Component details',result['table'].stencil.tolist(),
                                   format_func=lambda i:result['table'].loc[result['table'].stencil==i,'component'].iloc[0])
            row=result['table'].loc[result['table'].stencil==component].iloc[0]
            st.json({key:(None if pd.isna(value) else value.item() if isinstance(value,np.generic) else value) for key,value in row.items()},expanded=False)
            if isinstance(row.reference_bbox_xywh,str) and result['transform'] is not None:
                x,y,w,h=(int(v) for v in row.reference_bbox_xywh.split(','))
                points=np.float32([[[x,y],[x+w,y],[x+w,y+h],[x,y+h]]])
                projected=cv2.perspectiveTransform(points,result['transform'])[0]
                if np.isfinite(projected).all():
                    px,py,pw,ph=cv2.boundingRect(projected.astype(np.float32)); margin=max(8,round(max(pw,ph)*.2))
                    im=result['real']; x0=max(0,px-margin); y0=max(0,py-margin)
                    crop=im[y0:min(im.shape[0],py+ph+margin),x0:min(im.shape[1],px+pw+margin)]
                    if crop.size: st.image(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB),caption='Selected component detail',alt='Zoomed target component region')
            if result['diagnostic'] is not None:
                with st.expander('Registration diagnostics'):
                    st.image(cv2.cvtColor(result['diagnostic'],cv2.COLOR_BGR2RGB),alt='Reference and target feature correspondences')
            st.download_button('Download component CSV',result['table'].to_csv(index=False).encode(),'components.csv','text/csv')
            for label,image in [('CAD',result['cad']),('target',result['real'])]:
                ok,encoded=cv2.imencode('.png',image)
                if ok: st.download_button(f'Download {label} overlay',encoded.tobytes(),f'{label}.png','image/png')
            summary=pd.concat([item['table'].assign(image=item['name']) for item in results],ignore_index=True)
            st.download_button('Download batch CSV',summary.to_csv(index=False).encode(),'batch.csv','text/csv')
    except (ValueError,OSError,cv2.error,json.JSONDecodeError) as exc:
        st.error(f'Reference inspection failed: {exc}')
