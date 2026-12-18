from sim_core.synodic_chords import venus_flower,chord_points
from hud_overlay.draw_hud import format_star_clock
from sim_core.shot_design import SHOT_PRESETS
def test_flower():
    f=venus_flower();assert f['inferior_conjunction_count']==5;assert 13<f['venus_orbits_completed']<13.01;assert len(chord_points())==480
def test_clock():assert 'BILLION' in format_star_clock(1e9,True);assert 'KYR' in format_star_clock(40200,True)
def test_preset():assert SHOT_PRESETS['oblique_to_polar_mandala'].elev_end==86
