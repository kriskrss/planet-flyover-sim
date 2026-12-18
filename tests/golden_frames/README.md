# Golden reference frames (Rig v6 Phase 1)

Approved 270x480 gray stills, one pair per look-locked proof film:

    tests/golden_frames/<slug>/frame_0000.png
    tests/golden_frames/<slug>/frame_mid.png
    tests/golden_frames/<slug>/metrics.json

Budget: under 30 KB per still, under 900 KB total in this tree
(repo hygiene cap is 2 MB per tracked file). Checked by
verify.verify_visual_craft.golden_budget.

Create or refresh goldens only on the Mac, from an approved master
or preview, then review the stills in git before committing:

    python -m verify.verify_visual_craft FRAME0.png FRAMEMID.png \
        --slug probes-saturn-cassini --update-golden

Check a new render against the goldens (occupancy 4.5%..58% plus
SSIM >= 0.88 per still; missing goldens warn, they do not pass
silently):

    python -m verify.verify_visual_craft FRAME0.png FRAMEMID.png \
        --slug probes-saturn-cassini

Goldens for the 22 Rig v6 proof films were committed Dec 17,
2026, created on the Mac from the approved masters. Total is
1,029,280 bytes with 11 stills over 30 KB, so golden_budget
reports within_budget false against the guidance above. The
stills are the gate's own 270x480 gray output; shrinking them
means a gate-code change. Committing VM-synthesized stills
would lock in a look nobody approved, so refresh on the Mac.
