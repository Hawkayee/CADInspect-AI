from pathlib import Path
import io
import json
import numpy as np
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest


@pytest.mark.skipif(not Path('data/0000.json').exists(), reason='Private assessment data is not included')
def test_selection_filter_upload_and_export_controls():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'legacy_app.py', default_timeout=120).run()
    assert not app.exception
    assert len(app.selectbox[0].options) == 2
    app.selectbox[1].select('BG_00_TestImage.png').run()
    app.button[0].click().run(timeout=120)
    assert not app.exception and len(app.dataframe[0].value) == 32
    assert len(app.get('download_button')) == 3
    app.multiselect[0].set_value([]).run()
    assert len(app.dataframe[0].value) == 0
    app.multiselect[0].set_value(['uncertain']).run()
    assert len(app.dataframe[0].value) == 29
    app.multiselect[0].set_value(['not_observable']).run()
    assert len(app.dataframe[0].value) == 3
    app.selectbox[0].select(str(Path('data') / 'TestCase2')).run()
    assert not app.exception and not app.dataframe
    assert app.warning
    app.file_uploader[0].upload('bad.png', b'not an image').run()
    app.button[0].click().run(timeout=120)
    assert app.error and not app.exception and not app.dataframe
    app.file_uploader[0].upload('real.png', Path('data/TestCase2/BG_00.png').read_bytes()).run()
    app.button[0].click().run(timeout=120)
    assert not app.exception and not app.error and len(app.dataframe[0].value) == 32


def test_custom_uploads_and_input_change_invalidate_results():
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'legacy_app.py', default_timeout=120).run()
    app.checkbox[0].check().run()
    app.button[0].click().run()
    assert app.error and 'all four' in app.error[0].value
    rgb = np.zeros((96, 96, 3), np.uint8)
    mask = np.zeros((96, 96), np.uint8); mask[20:50, 20:50] = 7
    def png(arr):
        data = io.BytesIO(); Image.fromarray(arr).save(data, format='PNG'); return data.getvalue()
    app.file_uploader[0].upload('cad.png', png(rgb)).run()
    app.file_uploader[1].upload('mask.png', png(mask)).run()
    app.file_uploader[2].upload('map.json', json.dumps({'components':[{'id':7,'name':'part'}]}).encode()).run()
    app.file_uploader[3].upload('photo.png', png(rgb)).run()
    app.button[0].click().run(timeout=120)
    assert not app.exception and not app.error and len(app.dataframe[0].value) == 1
    app.file_uploader[3].upload('invalid.png', b'bad').run()
    assert not app.dataframe
    app.button[0].click().run()
    assert app.error and not app.dataframe
