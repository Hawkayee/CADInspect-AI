from pathlib import Path
import hashlib
import json
import cv2
import streamlit as st
from src.dataset import discover, load
from src.inspection import inspect
from src.custom_input import load_custom_bytes, load_photo_bytes

st.set_page_config(page_title='CADInspect-AI', layout='wide')
st.title('CADInspect-AI')
st.caption('Visual component inspection • similarity scores are not probabilities • review uncertain results')
workflow=st.sidebar.radio('Workflow',['Existing inspection','Assembly calibration','Reference inspection'],key='workflow')
if workflow == 'Assembly calibration':
    from src.profile_ui import calibration_page
    calibration_page()
    st.stop()
if workflow == 'Reference inspection':
    from src.profile_ui import inspection_page
    inspection_page()
    st.stop()
try:
    custom = st.sidebar.checkbox('Use custom assembly')
    if custom:
        st.sidebar.caption('Provide a CAD image, a lossless stencil, JSON mapping and a photograph.')
        custom_cad = st.sidebar.file_uploader('CAD reference', type=['png','jpg','jpeg','bmp'], max_upload_size=50)
        custom_mask = st.sidebar.file_uploader('Segmentation mask', type=['png','bmp'], max_upload_size=50)
        custom_mapping = st.sidebar.file_uploader('Component mapping JSON', type=['json'], max_upload_size=1)
        custom_real = st.sidebar.file_uploader('Photograph', type=['png','jpg','jpeg','bmp'], max_upload_size=50)
        uploaded_files = [custom_cad, custom_mask, custom_mapping, custom_real]
        values = [item.getvalue() if item is not None else None for item in uploaded_files]
        selection_key = ('custom', *(hashlib.sha256(value).hexdigest() if value is not None else None for value in values))
    else:
        datasets = discover(Path('data'))
        if not datasets:
            st.error('No valid datasets found under data/.'); st.stop()
        ds = st.sidebar.selectbox('Dataset', datasets, format_func=lambda d: str(d.directory))
        if ds.warning: st.warning(ds.warning)
        selected = st.sidebar.selectbox('Real image', ds.images, format_func=lambda p: p.name)
        uploaded = st.sidebar.file_uploader('Or upload a real image', type=['png','jpg','jpeg','bmp'], max_upload_size=50)
        upload_bytes = uploaded.getvalue() if uploaded else None
        selection_key = (str(ds.directory), hashlib.sha256(upload_bytes).hexdigest() if upload_bytes is not None else str(selected))
    landmark_file = st.sidebar.file_uploader('Optional landmark pairs JSON', type=['json'], max_upload_size=1)
    landmark_bytes = landmark_file.getvalue() if landmark_file else None
    selection_key += (hashlib.sha256(landmark_bytes).hexdigest() if landmark_bytes is not None else None,)
    if st.sidebar.button('Run inspection', type='primary'):
        st.session_state.pop('inspection', None)
        st.session_state.pop('selection_key', None)
        if custom:
            if any(value is None for value in values):
                raise ValueError('Upload all four custom inputs before running inspection')
            cad, mask, entries, real = load_custom_bytes(*values)
        else:
            cad, mask, entries = load(ds)
            real = load_photo_bytes(upload_bytes) if upload_bytes is not None else cv2.imread(str(selected), cv2.IMREAD_COLOR)
        landmarks = json.loads(landmark_bytes.decode('utf-8-sig')) if landmark_bytes is not None else None
        with st.spinner('Registering and comparing components...'):
            st.session_state['inspection'] = inspect(cad, mask, entries, real, landmarks=landmarks)
            st.session_state['selection_key'] = selection_key
    result = st.session_state.get('inspection') if st.session_state.get('selection_key') == selection_key else None
    if result:
        st.write('Alignment:', result.alignment)
        if not result.alignment['valid']: st.warning('Alignment failed. Outlines use an unverified size-only projection, not detected locations. Similarity scores are unavailable; review the original image.')
        if result.alignment.get('assisted'): st.warning('Human-assisted registration: point agreement does not validate unseen surfaces. Review all decisions.')
        counts = result.table.status.value_counts()
        a,b,c,d = st.columns(4)
        a.metric('Present', int(counts.get('present', 0))); b.metric('Missing', int(counts.get('missing', 0))); c.metric('Uncertain', int(counts.get('uncertain', 0))); d.metric('Not observable', int(counts.get('not_observable', 0)))
        filters = st.multiselect('Filter components', sorted(result.table.status.unique()), default=sorted(result.table.status.unique()))
        st.dataframe(result.table[result.table.status.isin(filters)], hide_index=True, width='stretch', alt='Component inspection statuses, reasons and similarity measurements')
        a,b = st.columns(2)
        a.image(cv2.cvtColor(result.cad_overlay, cv2.COLOR_BGR2RGB), caption='CAD', alt='CAD component outlines colored by inspection status')
        b.image(cv2.cvtColor(result.real_overlay, cv2.COLOR_BGR2RGB), caption='Real', alt='Photograph with projected component outlines; inspect the registration warning')
        st.download_button('Download CSV', result.table.to_csv(index=False).encode(), 'inspection.csv', 'text/csv')
        for label, image in [('CAD', result.cad_overlay), ('real', result.real_overlay)]:
            ok, encoded = cv2.imencode('.png', image)
            if ok: st.download_button(f'Download {label} PNG', encoded.tobytes(), f'{label}.png', 'image/png')
except (ValueError, OSError, cv2.error) as exc:
    st.error(f'Inspection failed: {exc}')
