UV ?= uv
BLENDER ?= blender
SLUG ?= same-stars-every-night
FILM_DIR := films/$(SLUG)
OUT_DIR := $(FILM_DIR)/out
SPEC := $(FILM_DIR)/spec.yaml
SCRIPT_MD := $(FILM_DIR)/SCRIPT.md

.PHONY: help test verify-spec bake score preview build verify sync clean

help:
	@echo "Planet Flyover simulation base targets:"
	@echo "  make test                     Run the full pytest suite"
	@echo "  make verify-spec SLUG=<slug>  Run Gate A spec and wording checks"
	@echo "  make bake SLUG=<slug>         Run Pass 1 physics truth bake"
	@echo "  make score SLUG=<slug>        Generate and loudness-normalize original score"
	@echo "  make preview SLUG=<slug>      Run Gates A/B and 4-frame look preview"
	@echo "  make build SLUG=<slug>        Render full sequence, HUD overlay, audio, and MP4"
	@echo "  make verify SLUG=<slug>       Run Gate C/D verification on out/master.mp4"
	@echo "  make sync SLUG=<slug>         Sync verified deliverables to Muse VM (Phase 5)"
	@echo "  make clean SLUG=<slug>        Remove intermediate PNG sequence directories"

test:
	$(UV) run pytest -v

verify-spec:
	$(UV) run python -m verify.verify_spec $(SPEC) --script $(SCRIPT_MD)

bake:
	$(UV) run python -m sim_core.bake $(SPEC) --out $(OUT_DIR)
	$(UV) run python -m verify.verify_truth $(OUT_DIR) --spec $(SPEC)

score:
	$(UV) run python -m audio_kit.score_gen --spec $(SPEC) --out $(OUT_DIR)/score_raw.wav
	$(UV) run python -m audio_kit.loudness $(OUT_DIR)/score_raw.wav $(OUT_DIR)/score.wav --target-lufs -16.0 --true-peak -1.2

preview: verify-spec bake
	@TEMPLATE=$$($(UV) run python -c "from sim_core.spec_schema import load_spec; print(load_spec('$(SPEC)').template)"); \
	PYTHONPATH=. $(BLENDER) -b --python-use-system-env --python blender_kit/templates/$${TEMPLATE}.py -- --spec $(SPEC) --truth $(OUT_DIR)/truth_frames.npz --out $(OUT_DIR) --preview
	$(UV) run python -m verify.verify_hud_bounds $(OUT_DIR)/screen_anchors.json --spec $(SPEC) --truth $(OUT_DIR)/truth_frames.npz
	$(UV) run python -m hud_overlay.composite --spec $(SPEC) --truth $(OUT_DIR)/truth_frames.npz --anchors $(OUT_DIR)/screen_anchors.json --out $(OUT_DIR) --preview

build: verify-spec bake score
	@TEMPLATE=$$($(UV) run python -c "from sim_core.spec_schema import load_spec; print(load_spec('$(SPEC)').template)"); \
	PYTHONPATH=. $(BLENDER) -b --python-use-system-env --python blender_kit/templates/$${TEMPLATE}.py -- --spec $(SPEC) --truth $(OUT_DIR)/truth_frames.npz --out $(OUT_DIR)
	$(UV) run python -m verify.verify_hud_bounds $(OUT_DIR)/screen_anchors.json --spec $(SPEC) --truth $(OUT_DIR)/truth_frames.npz
	$(UV) run python -m hud_overlay.composite --spec $(SPEC) --truth $(OUT_DIR)/truth_frames.npz --anchors $(OUT_DIR)/screen_anchors.json --audio $(OUT_DIR)/score.wav --out $(OUT_DIR)
	$(UV) run python -m verify.verify_film $(OUT_DIR)/master.mp4 --spec $(SPEC) --frames-dir $(OUT_DIR)/frames_comp --ig-mp4 $(OUT_DIR)/ig.mp4 --extract-dir $(OUT_DIR)/gate_frames

verify:
	@IG_FLAG=""; \
	if [ -f "$(OUT_DIR)/ig.mp4" ]; then IG_FLAG="--ig-mp4 $(OUT_DIR)/ig.mp4"; fi; \
	$(UV) run python -m verify.verify_film $(OUT_DIR)/master.mp4 --spec $(SPEC) $$IG_FLAG --extract-dir $(OUT_DIR)/gate_frames

sync:
	@if [ ! -f scripts/sync_to_channel.sh ]; then \
		echo "scripts/sync_to_channel.sh is not added until Phase 5."; \
		exit 1; \
	fi
	./scripts/sync_to_channel.sh $(SLUG)

clean:
	rm -rf $(OUT_DIR)/frames_3d $(OUT_DIR)/frames_comp $(OUT_DIR)/score_raw.wav
