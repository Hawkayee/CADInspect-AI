from pathlib import Path

from streamlit.testing.v1 import AppTest

import src.dashboard as dashboard
from src.profiles import list_profiles, load_profile


def test_operator_review_save_reload_and_navigation(tmp_path,monkeypatch):
    monkeypatch.setattr(dashboard,'PROFILE_ROOT',tmp_path)
    app=AppTest.from_file(Path(__file__).resolve().parents[1]/'app.py',default_timeout=120).run()
    app.radio(key='section').set_value('Calibration and diagnostics').run(timeout=120)
    assert not app.exception and not app.error
    app.button(key='assisted_correct_1').click().run(timeout=120)
    assert not app.session_state['active_assembly']['profile']['regions']['1'].get('decision')
    app.button(key='assisted_approve_1').click().run(timeout=120)
    state=app.session_state['active_assembly']['profile']['regions']['1']
    assert state['decision']=='approved' and state['reviewed'] and state['present']
    assert len(state['reference_box'])==4
    identity=app.session_state['active_assembly']['identity'][:8]
    slider=app.slider(key=f'ax_{identity}_1')
    slider.set_value(min(99.,slider.value+10)).run(timeout=120)
    app.button(key='assisted_sliders_1').click().run(timeout=120)
    state=app.session_state['active_assembly']['profile']['regions']['1']
    assert state['decision']=='needs_review' and not state['reviewed']
    app.button(key='assisted_approve_1').click().run(timeout=120)
    app.button(key='assisted_next').click().run(timeout=120)
    app.button(key='assisted_skipped_2').click().run(timeout=120)
    assert app.session_state['active_assembly']['profile']['regions']['2']['decision']=='skipped'
    app.button(key='assisted_next').click().run(timeout=120)
    app.button(key='assisted_rejected_3').click().run(timeout=120)
    app.button(key='assisted_save_profile').click().run(timeout=120)
    assert not app.exception and not app.error
    saved,_=load_profile(tmp_path,list_profiles(tmp_path)[0]['id'])
    assert [saved['regions'][str(i)]['decision'] for i in (1,2,3)]==['approved','skipped','rejected']
    app.button(key='assisted_load_profile').click().run(timeout=120)
    assert app.session_state['active_assembly']['profile']['regions']['1']['decision']=='approved'
    app.button(key='assisted_run_inspection').click().run(timeout=120)
    assert not app.exception and not app.error and len(app.get('download_button'))==4
    assert app.session_state['assessment_result']['method']=='operator-approved reference regions'
