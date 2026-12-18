import json,pathlib
from hud_overlay.stacked_infographic import row_boxes
def test_ladders():
    d=json.loads(pathlib.Path('data/scale_ladders_pinned.json').read_text())
    assert len(d['planets'])==12 and len(d['moons'])==12 and len(d['nebulae'])==9
    assert any(s.get('disputed') for s in d['stars'])
    ic=[g for g in d['galaxies'] if g['name']=='IC 1101'][0];assert ic['size_ly']==475000
def test_rows():assert len(row_boxes())==9 and row_boxes()[-1]['box'][2]<=890
