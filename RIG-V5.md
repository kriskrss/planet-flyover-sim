# Rig v5

Approved by Sai Dec 15, 2026. Merged programme: Wonder Phases 1 and 2,
JARVIS range-claim and Horizons items in Phase 2, Wonder Phase 3
surfaces with the JARVIS four named proofs, Wonder Phase 4 slate,
Wonder Phase 5 composable budget. Overrides applied: uharfbuzz over
CoreText for Indic shaping; legacy migrate on re-render, 20-film
performance stretch deferred (see below); scratch GC inside make
build scoped to the built film; SSIM in Phase 3 pixel depth.

## Landed

Phase 1, wire v4: stellar colour single source
(sim_core/stellar_color.py through materials and morphology, 45,000 K
cap), terminator helper driving the night-lights band, slow-swell
synthesis in score_gen from spec swell parameters (absent keeps the
current score exactly), sparkline block in the five-card schema with
render and composite, phrase captions for narrated films only, sky
dome alt-az and mission segment bake callers, Gate C2 in make build
and make verify, Blender tests skip with reason where Metal is
absent, timed bake line (slug, frame count, wall seconds), build-end
scratch GC scoped to the built film. Proof: star-types-ladder gains
swell and sparkline. The Sun direction in the runner already comes
from baked positions per frame, so the terminator falls where the
geometry says.

Phase 2, truth debt: catalogue single record for SMC (18,900 ly),
Fornax (4,600 ly), M87 (132,000 ly stellar diameter), termination
shock range 83.7 to 94 AU including the Voyager 2 crossing, rejected
values and definitions recorded in both pinned files, checksums
refreshed, consistency gate in make verify-data. Preview bake-hash
stamp; the composite marks stale previews in preview_report.json and
refuses to present them as current. Gate B2 measures tracked label
boxes and the home-pin box against cards and the safe zone. Rung
radii computed once in the bake (scale_journey_radii) and read as
data by the runner. inner_scale reader trace: the field is read by
scale_maps solar_system_log_v1 and gravity_sheet_v1 and set by live
specs, so it stays. Gate A2 hard-fails an exact range midpoint
asserted without naming it as the midpoint. Horizons state vectors
pin through tools/pin_object.py --horizons-vectors in the pinned
trajectory format. Proofs baked: galaxy-sizes-segue2-to-ic1101,
our-cosmic-address-fermi-bubbles.

Phase 3, surfaces: interior wedge mesh cut (105 degree sector) in
the Blender builder. DEM and moon product manifest with PDS and USGS
identifiers in tools/bootstrap_data.py, status reported on every
bootstrap and verify-data run; binaries stay out of git under
data/dem and data/moons. Fetch and first-fetch SHA-256 pinning are
deferred below, not landed. uharfbuzz Indic renderer
(hud_overlay/indic_render.py) draws shaped glyphs from outlines with
numeric parity; Noto Sans Devanagari and Telugu pinned through
bootstrap. The composite production route for localized cards is
deferred below. Compilation bridge cards rendered in the five-card
style and written by tools/build_compilation.py build() beside the
output; --execute fails loud until bridge segments join the concat,
so it cannot ship a compilation without them. Gate C2 pixel depth:
card contrast, banding, SSIM against the preview_comp frame nearest
the master mid frame, within a frame-distance cap and only when the
preview is not marked stale; no preview frame warns SSIM not run,
and a preview frame that cannot compare fails the gate. New interior, eclipse, and
magnetosphere actors with bake truth, disclosures, and runner
builders. Eclipse cones draw from the baked Moon scene anchor
toward Earth at declared display radii. Magnetosphere shell is a
faced mesh with an Earth body at the same display scale. Proof
films, five cards, claims bound to bake truth, Gates A and A2
passing: probes-saturn-cassini (mission segments drive the
composite segment pill; Cassini orbits Saturn in the bake at a
declared display orbit radius), inside-europa-ocean (wedge
cutaway; ice 15-25 km and ocean ranges stated as ranges in
SCRIPT.md), sky-eclipse-track (perigee cone model, path about
217 km, not Besselian; Moon altitude from ICRF ephemeris positions
with no second obliquity rotation), g5-solar-storm (Shue 1998
model values).

Phase 4, slate: per-film failure isolation by default, slate report
with gate results, master sizes, gate-record readiness (a film
without a complete gate record is passed but listed not ready),
variant stride reuse audit from the bake render plan, covers in the
slate from the first composited frame, analytics E1-E6 verdicts per
slate with the joined row count attached (INSUFFICIENT under 3 rows).

Phase 5, composable-first: coverage list in sim_core/coverage.py
(16 actor kinds, test-checked against the bake), bespoke budget test
(51 per-film sim_core modules, 44 Blender templates at baseline; a
new one needs a BESPOKE-REASON written escape), two data-only
archetype proofs passing Gates A and A2 (ladder-stars-data-only from
the pinned ladder table, peg-visitor-data-only from the synthetic
conic JD state table committed at data/pinned_tables/peg-visitor.json,
source and ecliptic frame recorded in the file, not a real visitor),
legacy converter tools/migrate_to_v3.py with make
migrate-v3 (fails loud without claims, never lifts numbers from
prose).

## Deferred, written down

- DEM and moon binaries unpinned, fetch not landed: manifest and
  per-run status reporting landed; the product URLs are landing
  pages, not files. Direct product file URLs, the multi-gigabyte
  PDS downloads, and their SHA-256 pins at first verified fetch
  happen on the production Mac. Until a binary verifies, no spec
  claims a real surface map for its body.
- 20-film legacy performance stretch: deferred by Sai override.
  Legacy films convert on re-render through migrate-v3 only, chosen
  by analytics when that data names them, not by folder order.
- Proof film previews and full builds in this sandbox: Blender
  renders abort without a Metal device here, so Phase 3 and 5 proofs
  are bake plus Gates A, A2, B1-verified here. Previews and masters
  run on the Mac (make preview, make build) where Metal exists; the
  suite now skips those renders with the reason instead of failing.
- Compilation execute path: bridge cards render and plan;
  --execute fails loud because bridge segments are not in the
  ffmpeg concat yet. Landing the bridge concat, then executing
  with real masters, stays an operator step.
- Hindi and Telugu full-film variants: renderer, parity, and shaping
  tests landed; the composite production route (locale flag,
  translations input, shaped drawing in five-card layout) is not
  wired, and a published locale variant proof composites from
  cached frames on the Mac slate once it is. No locale variant
  ships through the naive text path in the meantime.

Truth rule held throughout: numbers on screen come from catalogues
or integration, display scaling declared in spec and SCRIPT.md,
ranges stay ranges, no binary, font, or terrain in git, no secrets.
