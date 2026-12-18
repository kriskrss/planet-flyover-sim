import numpy as np
from verify.visual_bar_v7 import check_v7, anchor_contrast
from tools.score_idea import score
from tools.gate_record import compile_pack
def frame():
    a=np.zeros((480,270),dtype=np.uint8);a[150:330,45:225]=180;a[180:300,75:195]=255;return a
def test_v7_passes_structured():
    r=check_v7([frame(),frame()],anchors=[{'name':'x','center':(135,240),'r_px':60}],banding=0.01,wcag=7)
    assert r['metrics']['occupancy'][0]>0.045
def test_score_missing():
    assert score({'selection':{'awe':'x'}})['missing']
def test_gate_fields(tmp_path):
    (tmp_path/'spec.yaml').write_text('slug: x\nhybrid:\n  enabled: true\n')
    p=compile_pack(tmp_path);assert p['instagram_ai_label'] is True;assert p['generation_route']=='hybrid_restyle';assert p['publish_approved'] is False
