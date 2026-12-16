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

No goldens are committed yet. Phase 1 proof stills (Cassini,
Voyager) land from the Mac masters after the re-shoot; committing
VM-synthesized stills would lock in a look nobody approved.
