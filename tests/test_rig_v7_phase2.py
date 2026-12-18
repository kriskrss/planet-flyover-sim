import numpy as np
from verify.verify_hybrid_restyle import check
from tools.hybrid_restyle import prompt
def test_guard():
    a=np.zeros((200,200),dtype=np.uint8);a[60:140,60:140]=200
    assert check(a,a,[{'name':'Neptune','center':(100,100),'r_px':30}])['passed']
def test_prompt_no_text():assert 'No text' in prompt({'hybrid':{}})
