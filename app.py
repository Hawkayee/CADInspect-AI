"""CADInspect-AI Streamlit entry point. All uploaded data stays in session state."""
import streamlit as st
from src.dashboard import workspace, analysis, calibration_page, architecture

st.set_page_config(page_title='CADInspect AI | Visual inspection', page_icon=':material/precision_manufacturing:', layout='wide')
with st.sidebar:
    st.markdown('### :material/precision_manufacturing: CADInspect AI')
    st.caption('VISUAL INSPECTION WORKSPACE')
    section=st.radio('Navigation', ['Inspection workspace', 'Component analysis',
                                    'Calibration and diagnostics', 'System architecture'], key='section')
    st.space('large')
    st.caption('Prototype · review required')
    st.caption('Images and results are kept in this session. Similarity is not a probability.')

st.title('CADInspect AI', anchor=False)
st.caption('Reference-guided component inspection')
if section == 'Inspection workspace':
    workspace()
elif section == 'Component analysis':
    analysis()
elif section == 'Calibration and diagnostics':
    calibration_page()
else:
    architecture()
