UV ?= uv
BLENDER ?= blender
JOBS ?= 2
SLUG ?= same-stars-every-night
# Dark-space master encode contract (Rig v8 W1.4 / Carbon P0-7;
# keep in sync with hud_overlay/composite.py MASTER_CRF / MASTER_PRESET /
# X264_PARAMS). Adaptive gradient-only +-1.5 LSB dither + CRF 19 medium
# 10-bit keeps masters <45 MB (<7 Mbps), eliminates destructive CRF 23 ig.mp4
# re-encodes, and holds Mach banding <=0.015 on both master and ig.
MASTER_CRF ?= 19
MASTER_PRESET ?= medium
X264_PARAMS ?= aq-mode=3:aq-strength=1.25:psy-rd=1.5,1.00:deblock=-1,-1:no-dct-decimate=1:trellis=2:subme=8:qcomp=0.70
FILM_DIR := films/$(SLUG)
SCRIPT_MD := $(FILM_DIR)/SCRIPT.md
# VARIANT=<sec> builds that cut from a retimed spec into out/<sec>s/.
# Without it, the base spec builds into out/.
ifdef VARIANT
OUT_DIR := $(FILM_DIR)/out/$(VARIANT)s
SPEC := $(OUT_DIR)/spec.yaml
else
OUT_DIR := $(FILM_DIR)/out
SPEC := $(FILM_DIR)/spec.yaml
endif

.PHONY: help test verify-spec verify-visibility bake score preview build verify sync clean verify-hook verify-bh preflight review handoff postpack

help:
	@echo "Planet Flyover simulation base targets:"
	@echo "  make test                     Run the full pytest suite"
	@echo "  make verify-spec SLUG=<slug>  Run Gate A spec and wording checks"
	@echo "  make verify-visibility SLUG=<slug>  Run Gate B0 NumPy visibility check"
	@echo "  make bake SLUG=<slug>         Run Pass 1 physics truth bake + Gates B1/B0"
	@echo "  make score SLUG=<slug>        Generate and loudness-normalize original score"
	@echo "  make preview SLUG=<slug>      Run Gates A/B, keyframe-smart look preview, visual craft gate"
	@echo "  make preflight SLUG=<slug>    Bake, ten stills and quick checks in about a minute (GPU scenes)"
	@echo "  make review SLUG=<slug>       Finished film next to the approved ones, plus a scorecard"
	@echo "  make postpack SLUG=<slug>     Credits, music moments, covers and a caption draft for Muse"
	@echo "  make handoff SLUG=<slug>      Silent, small silent and review copies of a finished film"
	@echo "  make build SLUG=<slug> [JOBS=1] [VARIANT=<sec>]  Render 3D, HUD, audio, MP4 (VARIANT builds that cut into out/<sec>s/)"
	@echo "  make verify SLUG=<slug>       Run Gate C/D + B3 + visual craft verification on out/master.mp4"
	@echo "  make verify-hook SLUG=<slug>  Gate B3 hook/loop (v3 hook films; legacy skips)"
	@echo "  make verify-bh SLUG=<slug>    BH shadow verifier (black-hole ladder specs; others skip)"
	@echo "  make verify-data              Verify pinned data + DEM manifest (prints UNPINNED products)"
	@echo "  make compilation EPISODES=<episodes.json> [COMPILATION_OUT=<mp4>] [ASPECT=9:16] [EXECUTE=1]  Compilation dry-run plan (EXECUTE=1 concats)"
	@echo "  make sync SLUG=<slug>         Sync verified deliverables to Muse VM"
	@echo "  make clean SLUG=<slug>        Remove intermediate PNG sequence directories"

test:
	$(UV) run pytest -q -n 8

verify-spec:
	$(UV) run python -m verify.verify_spec $(SPEC) --script $(SCRIPT_MD)

verify-visibility:
	$(UV) run python -m verify.verify_visibility $(OUT_DIR) --spec $(SPEC)

ifdef VARIANT
$(SPEC): $(FILM_DIR)/spec.yaml tools/build_variant.py
	$(UV) run python tools/build_variant.py $(FILM_DIR)/spec.yaml $(VARIANT) --out $(SPEC)
endif

bake: $(if $(VARIANT),$(SPEC))
	$(UV) run python -m sim_core.bake $(SPEC) --out $(OUT_DIR)
	$(UV) run python -m verify.verify_truth $(OUT_DIR) --spec $(SPEC)
	$(UV) run python -m verify.verify_visibility $(OUT_DIR) --spec $(SPEC)
	@SCHEMA=$$($(UV) run python -c "from sim_core.spec_schema import load_spec; print(load_spec('$(SPEC)').schema_version)"); \
	if [ "$$SCHEMA" -ge 3 ]; then $(UV) run python -m verify.verify_claims $(SPEC) $(OUT_DIR)/truth_summary.json; \
	$(UV) run python -m tools.hook_report --spec $(SPEC) --out-dir $(OUT_DIR); fi
	@$(MAKE) --no-print-directory verify-bh SLUG=$(SLUG) $(if $(VARIANT),VARIANT=$(VARIANT),)
	$(UV) run python -m audio_kit.narrate --spec $(SPEC) --out-dir $(OUT_DIR) --align-only

preflight: verify-spec bake
	$(UV) run python -m tools.preflight $(SLUG)

review:
	$(UV) run python -m tools.review_sheet $(SLUG)

# Two looks at the film keep fine threads and stars clean in a copy small enough to send (under 30 MB).
REVIEW_X264 = -c:v libx264 -preset slower -b:v 6000k -maxrate 12000k -bufsize 24000k -x264-params aq-mode=1:psy-rd=0.6,0 -pix_fmt yuv420p

postpack:
	$(UV) run python tools/post_pack.py $(SLUG)

handoff:
	ffmpeg -v error -y -i $(OUT_DIR)/master.mp4 -c:v copy -an $(OUT_DIR)/$(SLUG)-silent.mp4
	ffmpeg -v error -y -i $(OUT_DIR)/ig.mp4 -c:v copy -an -movflags +faststart $(OUT_DIR)/$(SLUG)-for-muse.mp4
	ffmpeg -v error -y -i $(OUT_DIR)/master.mp4 $(REVIEW_X264) -pass 1 -passlogfile $(OUT_DIR)/review -an -f null -
	ffmpeg -v error -y -i $(OUT_DIR)/master.mp4 $(REVIEW_X264) -pass 2 -passlogfile $(OUT_DIR)/review -c:a aac -b:a 160k -movflags +faststart $(OUT_DIR)/$(SLUG)-review.mp4
	@rm -f $(OUT_DIR)/review-0.log $(OUT_DIR)/review-0.log.mbtree
	@ls -la $(OUT_DIR)/$(SLUG)-*.mp4
	@test -f $(OUT_DIR)/MUSE-EDIT-NOTES.md || echo "STILL TO WRITE: $(OUT_DIR)/MUSE-EDIT-NOTES.md (copy the layout of an earlier film)"

score:
	$(UV) run python -m audio_kit.score_gen --spec $(SPEC) --out $(OUT_DIR)/score_raw.wav --truth $(OUT_DIR)/truth_frames.npz --summary $(OUT_DIR)/truth_summary.json --out-dir $(OUT_DIR)
	$(UV) run python -m audio_kit.loudness $(OUT_DIR)/score_raw.wav $(OUT_DIR)/score.wav --target-lufs -16.0 --true-peak -1.2
	$(UV) run python -m audio_kit.narrate --spec $(SPEC) --out-dir $(OUT_DIR)

preview: verify-spec verify-data bake
	@RUNNER=$$($(UV) run python -c "from sim_core.spec_schema import load_spec; s=load_spec('$(SPEC)'); assert s.schema_version>=2 or s.template=='composable', f'Legacy v1 template {s.template!r} archived in v1-archive-2026-12-22'; print('blender_kit/scene_runner.py')"); \
	PYTHONPATH=. $(BLENDER) -b --python-use-system-env --python $${RUNNER} -- --spec $(SPEC) --truth $(OUT_DIR)/truth_frames.npz --out $(OUT_DIR) --preview --force
	$(UV) run python -m verify.verify_hud_bounds $(OUT_DIR)/screen_anchors.json --spec $(SPEC) --truth $(OUT_DIR)/truth_frames.npz
	$(UV) run python -m hud_overlay.composite --spec $(SPEC) --truth $(OUT_DIR)/truth_frames.npz --anchors $(OUT_DIR)/screen_anchors.json --out $(OUT_DIR) --preview --force
	$(UV) run python -m verify.verify_visual_craft --out-dir $(OUT_DIR) --spec $(SPEC)
	@$(MAKE) --no-print-directory verify-hook SLUG=$(SLUG) $(if $(VARIANT),VARIANT=$(VARIANT),)

build: verify-spec verify-data bake score
	@# frames_3d cache is hash-stamped (blender_kit/render_stamp.py):
	@# render_sharded purges stale frames when inputs changed.
	@TEMPLATE=$$($(UV) run python -c "from sim_core.spec_schema import load_spec; s=load_spec('$(SPEC)'); print('composable' if (s.schema_version>=2 or s.template=='composable') else s.template)"); \
	$(UV) run python tools/render_sharded.py --template $${TEMPLATE} --spec $(SPEC) --truth $(OUT_DIR)/truth_frames.npz --out $(OUT_DIR) --jobs $(JOBS) --blender $(BLENDER)
	$(UV) run python -m verify.verify_hud_bounds $(OUT_DIR)/screen_anchors.json --spec $(SPEC) --truth $(OUT_DIR)/truth_frames.npz
	$(UV) run python -m hud_overlay.composite --spec $(SPEC) --truth $(OUT_DIR)/truth_frames.npz --anchors $(OUT_DIR)/screen_anchors.json --audio $(OUT_DIR)/score.wav --out $(OUT_DIR) --crf $(MASTER_CRF) --preset $(MASTER_PRESET) --x264-params "$(X264_PARAMS)"
	@# Publish gates: the writer runs every named gate on this master
	@# and binds gate_results.json to spec+master sha256; gate-record
	@# then compiles publish_approved from that bound record only.
	$(UV) run python -m tools.gate_results films/$(SLUG) --out-dir $(OUT_DIR) --spec $(SPEC)
	$(if $(VARIANT),@echo "variant build: gate record stays with the base film",$(UV) run python -m tools.gate_record films/$(SLUG))
	$(UV) run python -m tools.scratch_gc --slug $(SLUG) --immediate --apply

verify:
	$(UV) run python -m tools.gate_results films/$(SLUG) --out-dir $(OUT_DIR) --spec $(SPEC)
	$(if $(VARIANT),@echo "variant verify: gate record stays with the base film",$(UV) run python -m tools.gate_record films/$(SLUG))

sync:
	./scripts/sync_to_channel.sh $(SLUG)

clean:
	rm -rf $(OUT_DIR)/frames_3d $(OUT_DIR)/frames_comp $(OUT_DIR)/score_raw.wav

# Rig v3 targets (Dec 15, 2026)
.PHONY: bootstrap-data verify-data verify-claims variants slate new-peg compilation

bootstrap-data:
	$(UV) run python tools/bootstrap_data.py

# DEM leg: fetch_dem status validates data/dem_manifest.json against
# its schema and prints each product's pin state. UNPINNED products
# are reported, not hidden, but do not fail the build: no spec may
# claim a real surface map for them until a derived 2K product is
# pinned (see data/DEM_SOURCES.md). A malformed manifest fails here.
verify-data:
	$(UV) run python tools/bootstrap_data.py --verify-only
	$(UV) run python tools/check_catalogue_consistency.py
	$(UV) run python tools/fetch_dem.py status

# Rig v6 Phase 5 compilation: dry-run plan + bridge cards by default,
# EXECUTE=1 concats under one continuous score. EPISODES is a JSON
# list of {slug, master, duration_sec?, title?}.
COMPILATION_OUT ?= out/compilation/master.mp4
ASPECT ?= 9:16
compilation:
	@test -n "$(EPISODES)" || { echo "usage: make compilation EPISODES=<episodes.json> [COMPILATION_OUT=<mp4>] [ASPECT=9:16|16:9] [EXECUTE=1]"; exit 2; }
	$(UV) run python tools/build_compilation.py --episodes $(EPISODES) --out $(COMPILATION_OUT) --aspect $(ASPECT) $(if $(EXECUTE),--execute,)

verify-claims:
	$(UV) run python -m verify.verify_claims $(SPEC) $(OUT_DIR)/truth_summary.json

variants: bake
	@echo "Variant packages written by bake to $(OUT_DIR)/<dur>s/ (30/45/60 from one bake)"

slate:
	$(UV) run python tools/run_slate_variants.py $(SLATE) --jobs $(JOBS)

new-peg:
	$(UV) run python tools/new_peg.py --franchise $(FRANCHISE) --slug $(SLUG) --title "$(TITLE)"

# Gate B3: unconditional for schema_version >= 3 / v6 films. The
# schema requires the hook or loop claim, so a v3 film cannot opt
# out by omitting it. Legacy schema < 3 films skip.
verify-hook:
	@GATE=$$($(UV) run python -c "from sim_core.spec_schema import load_spec; s=load_spec('$(SPEC)'); print(1 if s.schema_version>=3 or s.packaging.script_contract=='v6' else 0)"); \
	if [ "$$GATE" = "1" ]; then \
		$(UV) run python -m tools.hook_report --spec $(SPEC) --out-dir $(OUT_DIR) && \
		$(UV) run python -m verify.verify_hook_and_loop $(OUT_DIR)/hook_report.json; \
	else echo "Gate B3 skip: legacy film, no hook or loop claim"; fi

# BH shadow truth: runs for every spec with a black-hole actor,
# body, tidal/capture parent or ladder, not only ladders.
verify-bh:
	@BH=$$($(UV) run python -c "from sim_core.spec_schema import load_spec; from verify.verify_bh_shadow import spec_has_black_hole; print(1 if spec_has_black_hole(load_spec('$(SPEC)')) else 0)"); \
	if [ "$$BH" = "1" ]; then $(UV) run python -m verify.verify_bh_shadow --spec $(SPEC); \
	else echo "BH verifier skip: no black-hole actor in spec"; fi

gc:
	$(UV) run python -m tools.scratch_gc $(if $(APPLY),--apply,)

migrate-v3:
	$(UV) run python tools/migrate_to_v3.py $(SPEC)

animatic:
	$(UV) run python -m tools.animatic films/$(SLUG)/spec.yaml --out films/$(SLUG)/out

gate-record:
	$(UV) run python -m tools.gate_record films/$(SLUG)

# Run the named publish gates on the current master and write the
# hash-bound out/gate_results.json (make build/verify do this too).
gate-results:
	$(UV) run python -m tools.gate_results films/$(SLUG) --out-dir $(OUT_DIR) --spec $(SPEC)

# Preview-first batch calibration: METRICS=<json> or FRAMES=<dir>.
# Dry run by default; APPLY=1 writes spec changes in one batch.
calibrate:
	$(UV) run python tools/calibrate_proofs.py $(if $(METRICS),--metrics $(METRICS),) $(if $(FRAMES),--frames-root $(FRAMES),) $(if $(APPLY),--apply,)

verify-pixels:
	$(UV) run python -m verify.verify_pixel_gate films/$(SLUG)/out/master.mp4 --spec films/$(SLUG)/spec.yaml

# Rig v8 Phase 8 (M1.4): synchronized split-screen renderer & clean gen-video overlay route.
.PHONY: split-view-proof hybrid-overlay
SPLIT_OUT ?= out/split_view_proof
OVERLAY_OUT ?= out/hybrid_overlay_proof
split-view-proof:
	$(UV) run python -m blender_kit.split_view proof --out $(SPLIT_OUT) --frames 90 --fps 30
hybrid-overlay:
	$(UV) run python -m tools.hybrid_overlay $(if $(BASE),--base $(BASE),--synthetic-base) --out $(OVERLAY_OUT) $(if $(TRIM),--trim-to-spec,)
