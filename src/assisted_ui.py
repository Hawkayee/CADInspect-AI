"""Interactive, explicit per-component review inside the existing dashboard."""
from __future__ import annotations

import cv2
import numpy as np
import streamlit as st

from src.assisted_mapping import proposed_region, validate_box
from src.calibration_widget import region_picker


def _move_component(entries, amount):
    current=st.session_state.get('cal_component',entries[0])
    index=next((i for i,e in enumerate(entries) if e['StencilValue']==current['StencilValue']),0)
    st.session_state['cal_component']=entries[max(0,min(len(entries)-1,index+amount))]


def review_component(active,cad,labels,entries,reference,matrix,selected):
    """Display a component and require an explicit action for each decision."""
    profile=active['profile']; value=int(selected['StencilValue']); identity=active['identity'][:8]
    settings=profile['regions']; setting=settings.get(str(value),{})
    decisions=sum(1 for e in entries if settings.get(str(e['StencilValue']),{}).get('decision') in ('approved','rejected','skipped'))
    st.subheader('Assisted component mapping')
    st.progress(decisions/len(entries),text=f'{decisions} of {len(entries)} components reviewed or skipped')
    left,right=st.columns(2)
    left.button('Previous component',key='assisted_previous',on_click=_move_component,args=(entries,-1),width='stretch')
    right.button('Next component',key='assisted_next',on_click=_move_component,args=(entries,1),width='stretch')
    st.write(f"**{value} · {selected['Name']}**")
    raw=(labels==value).astype(np.uint8); count=int(raw.sum())
    if count:
        x,y,w,h=cv2.boundingRect(raw); pad=max(5,round(max(w,h)*.08))
        x0=max(0,x-pad);y0=max(0,y-pad);x1=min(cad.shape[1],x+w+pad);y1=min(cad.shape[0],y+h+pad)
        crop=cad[y0:y1,x0:x1].copy(); contours,_=cv2.findContours(raw[y0:y1,x0:x1],cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(crop,[c for c in contours if len(c)>=3],-1,(0,185,255),2)
        st.image(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB),caption=f'CAD component {value}: {selected["Name"]}',
                 alt='CAD crop with original stencil fragments outlined',width='stretch')
    else:
        st.warning('This stencil ID has no CAD pixels. Its location cannot be established from the supplied mask.')
    suggestion=proposed_region(labels,value,matrix,reference.shape) if count else None
    if suggestion is None and count: st.info('No reliable automatic region is available. Draw a rectangle manually if you can identify the component.')
    st.caption('The outline is only a suggestion. Drag a new rectangle around the component in the reference photograph; approve only if you can identify it and see it in the reference.')
    box=setting.get('reference_box') or (list(suggestion) if suggestion else None)
    revision=st.session_state.get('cal_revision',0)
    key=f'assisted_box_{identity}_{revision}_{value}'
    # Keyboard-accessible alternative uses proportions, not typed pixel values.
    with st.expander('Adjust region with keyboard sliders'):
        default=box or [0,0,max(7,reference.shape[1]//10),max(7,reference.shape[0]//10)]
        h,w=reference.shape[:2]
        dx,dy,dw,dh=default
        a,b=st.columns(2)
        sx=a.slider('Left edge (%)',0.0,99.0,min(99.,100.*dx/w),0.1,key=f'ax_{identity}_{value}')
        sy=b.slider('Top edge (%)',0.0,99.0,min(99.,100.*dy/h),0.1,key=f'ay_{identity}_{value}')
        sw=a.slider('Width (%)',0.2,100.0,max(.2,min(100.,100.*dw/w)),0.1,key=f'aw_{identity}_{value}')
        sh=b.slider('Height (%)',0.2,100.0,max(.2,min(100.,100.*dh/h)),0.1,key=f'ah_{identity}_{value}')
        if st.button('Use slider region',key=f'assisted_sliders_{value}'):
            px,py=round(sx*w/100),round(sy*h/100)
            candidate=[px,py,min(w-px,max(7,round(sw*w/100))),min(h-py,max(7,round(sh*h/100)))]
            validate_box(candidate,reference.shape)
            st.session_state[key]={'box':candidate}
    picked=region_picker(reference,box,key=key)
    selected_box=picked.box if picked.box is not None else box
    if selected_box:
        selected_box=list(validate_box(list(selected_box),reference.shape))
        if setting.get('decision')=='approved' and selected_box!=setting.get('reference_box'):
            # Editing a reviewed rectangle invalidates its review. Drawing a
            # rectangle is never enough to review or approve the new one.
            setting.pop('reference_box',None)
            setting.update(decision='needs_review',reviewed=False,present=False)
            st.session_state.pop('assessment_result',None)
            st.session_state.pop('assisted_batch_result',None)
            st.warning('The approved region changed. Approve the new region before using it for inspection.')
        x,y,w,h=selected_box;pad=max(8,round(max(w,h)*.2))
        preview=reference[max(0,y-pad):min(reference.shape[0],y+h+pad),max(0,x-pad):min(reference.shape[1],x+w+pad)]
        st.image(cv2.cvtColor(preview,cv2.COLOR_BGR2RGB),caption='Selected reference region and surroundings',
                 alt='Reference crop for operator review',width='stretch')
    st.caption('Current decision: '+setting.get('decision','not reviewed'))
    a,b,c,d=st.columns(4)
    if a.button('Approve region',key=f'assisted_approve_{value}',disabled=not bool(count),width='stretch'):
        if not selected_box: raise ValueError('Draw or select a reference region before approving it.')
        settings[str(value)]={'decision':'approved','reviewed':True,'present':True,'reference_box':selected_box,
                              'dx':0,'dy':0,'empty_reviewed':False}
        st.session_state.pop('assessment_result',None)
        st.session_state.pop('assisted_batch_result',None)
        st.success('Region approved by operator in this session. Save the assembly profile to keep it.')
        st.rerun()
    if b.button('Correct region',key=f'assisted_correct_{value}',width='stretch'):
        if not selected_box: raise ValueError('Draw or select a region to correct the proposal.')
        # Drafts never enter the reviewed mapping until the operator approves.
        st.session_state[f'assisted_draft_{identity}_{value}']=selected_box
        st.info('Correction selected. Approve it when the component and location are verified.')
    for col,decision,label in [(c,'rejected','Reject proposal'),(d,'skipped','Skip component')]:
        if col.button(label,key=f'assisted_{decision}_{value}',width='stretch'):
            settings[str(value)]={'decision':decision,'reviewed':False,'present':False,'dx':0,'dy':0,'empty_reviewed':False}
            st.session_state.pop('assessment_result',None)
            st.session_state.pop('assisted_batch_result',None)
            st.rerun()
