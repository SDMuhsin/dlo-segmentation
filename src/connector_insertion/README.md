# connector_insertion

Swaps the little point-splat connector blobs in the PointWire renders for real 3D
connector models (GLB etc.). The swap happens in 3D, after harness colouring and
before rasterisation, so lighting, labels and depth treat the new points like any
others. Off by default; with it off, renders are byte-identical.

## Quick start

```bash
cd /workspace/kiat_crefle

# 1. Convert the models once (re-run after adding or editing one)
PYTHONPATH=src ./env/bin/python -m connector_insertion.build_library

# 2. Render with the stage on
KIAT_OUTPUT_ROOT=data/render_3way_conninsert KIAT_DATASET_MODE=phase13 \
KIAT_BG_DIR=data/textures/backgrounds_p4orig11 KIAT_DLO_UNICOLOR=1 \
KIAT_P13_LIGHTING=1 KIAT_CONNINS=1 KIAT_CONNINS_SCALE_MULT=2.0 \
./env/bin/python src/render_full_dataset.py --workers 8
```

`KIAT_CONNECTOR_SCALE` still only affects the original class-3 points. Inserted
points ignore it unless `KIAT_CONNINS_USE_CONNECTOR_DISC=1`.

## How it fits together

```
GLB files --build_library--> data/connector_models_3d/_library/<name>.npz

per rendered source (static phase9/11/12/13 renders only):
  pcl, seg, point_rgb --> plan_connector_insertion() --> ConnectorInsertion
      slots.py      find connector clusters (seg==3): axis, length, width, wire side
      placement.py  scale + rigid transform of an asset into the slot
      colour.py     native colours, wire tint, jitter, colour variants
  harness[~drop_mask] + extra points go into the combined cloud
  apply_scene_lighting lights them with everything else
  rasterize_view writes them as PNG label 4, z-buffered
```

| Module | What it does |
|---|---|
| `constants.py` | `INSERTED_CONNECTOR_LABEL` (103), pixel scale, RNG offset. |
| `config.py` | `ConnectorInsertionConfig`, frozen dataclass with every knob. `from_env`, `from_dict`, `from_json`. |
| `library.py` | Reads the `.npz` library. Include/exclude globs, weights. |
| `assets.py` | Mesh loading, textured surface sampling, canonicalisation, outer-shell filter (needs trimesh). |
| `build_library.py` | CLI that builds the library and keeps `manifest.json` up to date. |
| `slots.py`, `placement.py`, `colour.py` | See diagram. |
| `insert.py` | `plan_connector_insertion`, the single entry point. Does not mutate its inputs. |
| `zoom.py` | Close-up views, see below. |
| `tests/` | unittest suite. |

`plan_connector_insertion(pcl, seg, point_rgb, cfg, rng, library)` returns
`drop_mask`, `extra_pts`, `extra_rgb`, `extra_labels` and a `report` dict. Empty
result if the stage is off, the library is empty, or there is no slot.

The saved `pointclouds/*.npy` and `labels/*.npy` are untouched. With the stage on,
each source also gets `<split>/<set>/connector_insertion/<frame>.json` (planner
report) and `metadata.json` gets a `connector_insertion` block with the config.

## Asset frame

Each library file is a coloured surface point cloud: centred at the origin, long
axis on +X with length 1.0, cable end at -X, mating end at +X, Y the wider
cross-section, colours uint8 BGR. Placement points -X at the wire, so the cable
end always sits at the wire end of the slot.

## Knobs

Every config field is also an env var `KIAT_CONNINS_<FIELD>`. Master switch is
`KIAT_CONNINS`. Lists are comma separated, weights are `name=w,name=w`.

| Field | Default | Meaning |
|---|---|---|
| `enabled` (`KIAT_CONNINS`) | off | Master switch. |
| `library_dir` | `data/connector_models_3d/_library` | Library folder. |
| `include`, `exclude`, `weights` | all, none, 1 each | Asset selection. |
| `replace_prob` | 1.0 | Chance a slot is replaced. |
| `max_per_frame` | 24 | Max replaced slots per source, largest first. |
| `fit_mode` | `length` | `length`, `width`, `min`, `max` or `geomean` of the two scales. |
| `scale_mult`, `scale_jitter` | 1.0, 0 | Global size multiplier, +- fraction jitter. |
| `min_length_px`, `max_length_px` | 12, 48 | Clamp on final connector length. |
| `px_per_unit` | 218.18 | Renderer SCALE. |
| `roll_mode`, `roll_deg` | `random`, 0 | Roll about the axis: `random`, `fixed`, `none`. |
| `tilt_jitter_deg`, `flip_prob` | 0, 0 | Axis tilt, mirror probability. |
| `wire_overlap_frac` | 0 | Fraction of length pushed into the wire. |
| `wire_tint` | 0 | 0 native colours, 1 recoloured to the frame's mean wire colour. |
| `asset_color_jitter` | 0 | +- fraction brightness and per-channel gain. |
| `light_variant_prob` | 0 | Share turned white/pale plastic (luminance 180 to 240). |
| `metal_variant_prob` | 0 | Share turned grey/silver metal, mating end at least 195 to 240. |
| `colour_variant_prob` | 0 | Share recoloured to a random hue, saturation 0.35 to 0.9. The three probabilities sum to at most 1; the rest stay native. |
| `hue_jitter_deg`, `sat_jitter` | 0, 0 | Global hue rotation and saturation scale, applied after the variant. |
| `spacing_px`, `min_points`, `max_points` | 0.5, 300, 8000 | Point budget per connector. |
| `cluster_eps`, `min_cluster_points` | 0.05, 8 | DBSCAN slot detection. |
| `split_large`, `split_length_px` | off, 40 | KMeans split of merged clusters. |
| `use_connector_disc` | off | Splat inserted points with the `KIAT_CONNECTOR_SCALE` disc. |
| `seed_salt` | 0 | Added to the planner seed. |

RNG is `RandomState(set_id*1000 + frame_id + 733 + seed_salt)`, shared with no other
renderer stream. Each slot draws a fixed number of values, so changing one knob does
not reshuffle the other slots.

Colour: with `KIAT_DLO_UNICOLOR=1` the harness and its connectors share the wire
texture. Native-coloured inserted connectors reintroduce a connector/wire colour
difference; `wire_tint` controls how much of it stays. The variant knobs exist because
three dark models give almost no colour range. They draw from their own stream, so
pose and points are identical with the knobs on or off, and at 0 the result equals
`tint_and_jitter`. Keep some share native so dark connectors stay in the mix. The
chosen variant is logged per connector in the per-source JSON (`colour_variant`).

## Adding models

1. Drop the file (`.glb`, `.gltf`, `.obj`, `.stl`, `.ply`) into `data/connector_models_3d/`.
2. Run the build command. A stub appears in `manifest.json`.
3. Fill in `source_url`, `creator`, `license`. Set `license_verified` only after reading the source page.
4. Check a scatter plot of the `.npz`. If the cable end is wrong, set `cable_end` in the manifest (`+x`, `-x`, `+y`, `-y`, `+z`, `-z`, in the model's own frame) and rebuild with `--force`.

The builder samples 400k points, reads the base colour texture via UV (downscaled
above 1024 px) or falls back to the material colour, and drops points not visible
from any of 32 directions (`--no-shell` keeps them). The cable end is auto-detected
as the narrower end; that can fail on models without a strain relief, hence the override.

## Zoom views

Standard renders are orthographic at 218 px/unit, so a connector is 12 to 48 px long.
Zoom views add N extra 640x480 close-ups per source, centred on a connector slot.
Off by default (`KIAT_CONNINS_ZOOM_VIEWS=0`). Needs `KIAT_CONNINS=1` and a static
phase12/phase13 render.

```bash
KIAT_CONNINS=1 KIAT_CONNINS_SCALE_MULT=2.0 KIAT_CONNINS_ZOOM_VIEWS=3 ... python src/render_full_dataset.py
PYTHONPATH=src ./env/bin/python -m connector_insertion.zoom_preview --set 0 --frame 5 --zoom 4 --asset usb-a_tip
```

What happens per view (`zoom.py`, runs after the six standard views):

- Camera: a canonical view (optionally perturbed), centred near the slot with jitter.
  Zoom is picked so the connector covers a random fraction of the frame height. Views
  that foreshorten or occlude the connector are retried up to `zoom_max_attempts`.
- Connectors are re-sampled from the library at `zoom_connector_spacing_px` on screen,
  same pose and colours. Wire points are replaced by a smooth tube along the skeleton
  (`zoom_wire_densify`). Scene points keep their baked colours with splat radius `ceil(zoom)`.
- The `bottom` view is excluded by default: from there floor points sit in front of the
  harness. Background points nearer than the harness are culled in any view.
- Backdrop: `crop` resizes the camera window of the 2D photo; `static` keeps it as is.
- Outputs: `{src:04d}_{anim:02d}_zoom{j}.png` in `rgb/`, `depth/`, `label/`, plus a
  `zoom_views` list in the per-source JSON. `prepare_dformer_data.py --include-zoom`
  stages them. A zoom view follows its source's split, so no leakage.
- RNG: `RandomState(set_id*1000 + frame_id + 1531 + seed_salt)`.

| Field | Default | Meaning |
|---|---|---|
| `zoom_views` | 0 | Close-ups per source. |
| `zoom_target_frac_min/max` | 0.10 / 0.45 | Connector length over frame height. |
| `zoom_min/max` | 1.5 / 8.0 | Clamp on the zoom factor. |
| `zoom_centre_jitter`, `zoom_centre_bias` | 0.08, 0.3 | Centre jitter (frame fraction), position along the connector (0 cable end, 1 tip). |
| `zoom_rotation_mode`, `zoom_perturb_deg` | canonical, 15 | `canonical` or `perturb`. |
| `zoom_min_projected_frac` | 0.6 | Skip views foreshortening the connector below this. |
| `zoom_max_attempts`, `zoom_min_visible_frac`, `zoom_min_connector_px` | 3, 0.6, 100 | Occlusion retry rule. |
| `zoom_wire_densify`, `zoom_wire_step_px`, `zoom_wire_splat_radius` | on, 1.5, 2 | Wire tube. |
| `zoom_bg_radius_mult` | 1.0 | Scene splat radius multiplier. |
| `zoom_backdrop_mode` | crop | `crop` or `static`. |
| `zoom_connector_spacing_px`, `zoom_max_points`, `zoom_connector_radius` | 0.7, 150000, 1 | Connector sampling. |
| `zoom_exclude_views` | bottom | Canonical views never used as zoom base. |
| `zoom_fallback` | skip | `skip` or `wire` for sources with no slot. |

Known limits: the point-splat scene looks dotted at 5x and above, the backdrop gets
blurry, `KIAT_CONNECTOR_SCALE` discs and `KIAT_P26_SOFTEDGE` are not applied in zoom
views, and the connectors are mostly flat dark plastic with no per-point shading.

## Tests

```bash
cd /workspace/kiat_crefle
PYTHONPATH=src ./env/bin/python -m unittest discover -s src/connector_insertion/tests -t src -v
```

## Limits

Static renders only (`num_frames == 1`); the animated mode raises. Wire-free frames
skip the planner. Models have no lighting beyond what `apply_scene_lighting` bakes,
so dark plastic is a dark silhouette at 12 to 25 px.
