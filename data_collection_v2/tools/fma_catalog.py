"""Sequence catalog and filters for data_collection_v2. No Isaac Sim import: list options and pick sequences on any Python.

The 72 sequences and their scheduled sky / overlay / pattern / camera placement are defined here (same formulas
as the generator). `./tools/run_preset.sh list` prints them. Env filters (also accepted as flags):

  PATTERN=horizon_split|through_trees|along|out_of|groups
  CAMS=field|trees|mixed          mixed = both field and in-trees sequences
  VIEW=up|horizon|canopy
  DENSITY=sparse|medium|dense
  WEATHER=clear|cloudy|overcast|dusk|none|haze|fog|rain|rain_light|rain_heavy
          or a pair: WEATHER=clear,fog   (sky,overlay). `rain` = rain_light.
  OVERLAY=none|haze|fog|rain_light|rain_heavy
  DISTRACTORS=on|few|many|none    on = keep few/many, replace none with few
  ALL=1                           with the `run` preset: every match, not just the first

PATTERN / CAMS / VIEW / DENSITY select sequences. WEATHER / OVERLAY / DISTRACTORS, when set, override the
scheduled values on the sequences that will be rendered (recorded in meta.json)."""
import argparse, os, sys, textwrap

SKY_CATS = ["clear", "cloudy", "overcast", "dusk"]
OVERLAYS = ["none", "haze", "none", "fog", "rain_light", "rain_heavy"]   # cycle used when building the 72 (none is listed twice on purpose)
OVERLAY_NAMES = ["none", "haze", "fog", "rain_light", "rain_heavy"]
DX_LEVELS = ["none", "few", "many"]
VIEWS = ["up", "horizon", "canopy"]
DENS = {"sparse": (1, 10), "medium": (11, 50), "dense": (51, 150)}
PER = 6
EDGE_MODES = ["none", "along", "out_of"]
H_MODES = EDGE_MODES + ["through_trees"]
C_MODES = ["none", "through_trees"]
PATTERNS = ["horizon_split", "through_trees", "along", "out_of", "groups"]
CAM_PLACES = ["field", "trees", "mixed"]
# curated presets (distractors forced on at run time). test_video is short (FRAMES=40, FRAMES_SPLIT=80, 2 cameras).
TEST_VIDEO = ["horizon_split_medium_05", "horizon_medium_01", "canopy_medium_00", "up_medium_01"]
SMALL = [
    "horizon_split_sparse_00",   # train, field, horizon_split, clear
    "horizon_medium_00",         # train, field, along, clear
    "horizon_medium_01",         # train, field, out_of, cloudy + fog
    "horizon_dense_01",          # train, field, through_trees, overcast + heavy rain
    "up_sparse_00",              # train, field looking up, groups, clear
    "canopy_medium_00",          # train, in the trees looking out, through_trees, dusk
    "canopy_medium_01",          # train, in the trees looking up, groups, clear + fog
    "horizon_split_medium_04",   # val, field, horizon_split, dusk + haze
    "canopy_medium_04",          # val, in the trees looking out, through_trees, dusk
    "horizon_split_medium_05",   # test, field, horizon_split, clear
    "canopy_sparse_05",          # test, in the trees looking out, through_trees, dusk + heavy rain
]

def specs(seed=20261201, fr_split=150):
    """72 sequences: view x density x 6 (0-53), then horizon_split x density x 6 (54-71). k 0-3 train, 4 val, 5 test."""
    out = []
    for vi, v in enumerate(VIEWS):
        for di, d in enumerate(DENS):
            for k in range(PER):
                g = vi * 3 + di; sky = SKY_CATS[(k + g) % 4]; ov = OVERLAYS[(k + 2 * g) % 6]
                if ov.startswith("rain") and sky == "clear": sky = "overcast"
                em = C_MODES[(k + di) % 2] if v == "canopy" else (H_MODES[(k + di) % 4] if v == "horizon" else EDGE_MODES[(k + di) % 3])
                out.append(dict(seq_id=f"{v}_{d}_{k:02d}", view=v, density=d, k=k, split="train" if k < 4 else ("val" if k == 4 else "test"),
                                sky=sky, overlay=ov, distractor_level=DX_LEVELS[(2 * k + g + 1) % 3], edge_mode=em, seed=seed + 1000 * g + k))
    out = sorted(out, key=lambda s: (s["k"], VIEWS.index(s["view"]), list(DENS).index(s["density"])))
    sp2 = []
    for di, d in enumerate(DENS):
        for k in range(PER):
            g = 9 + di; sky = SKY_CATS[(k + 3 * di) % 4]; ov = OVERLAYS[(k + 3 * di) % 6]
            if ov.startswith("rain") and sky in ("clear", "dusk"): sky = "overcast"
            sp2.append(dict(seq_id=f"horizon_split_{d}_{k:02d}", view="horizon", scenario="horizon_split", density=d, k=k,
                            split="train" if k < 4 else ("val" if k == 4 else "test"), sky=sky, overlay=ov,
                            distractor_level=("few", "many")[(k + di) % 2], edge_mode="horizon_split", frames=fr_split, seed=seed + 1000 * g + k))
    return out + sorted(sp2, key=lambda s: (s["k"], list(DENS).index(s["density"])))

def pattern_of(sp):
    if sp.get("scenario") == "horizon_split" or sp.get("edge_mode") == "horizon_split": return "horizon_split"
    if sp.get("edge_mode") in (None, "none"): return "groups"
    return sp["edge_mode"]

def cams_of(sp):
    """field = tripods in the open field; trees = tripods inside the forest (canopy views)."""
    return "trees" if sp.get("view") == "canopy" else "field"

def classify(sp):
    return dict(seq_id=sp["seq_id"], view=sp["view"], pattern=pattern_of(sp), cams=cams_of(sp), sky=sp["sky"], overlay=sp["overlay"],
                density=sp["density"], distractors=sp["distractor_level"], split=sp["split"], frames=sp.get("frames", 60),
                edge_mode=sp.get("edge_mode", "none"))

def parse_weather(s):
    """'clear' / 'fog' / 'clear,fog' / 'rain' -> (sky or '', overlay or '')."""
    if not s: return "", ""
    parts = [x.strip().lower().replace("-", "_") for x in s.split(",") if x.strip()]
    if len(parts) == 1 and parts[0] == "rain": parts = ["rain_light"]
    sky, ov = "", ""
    for p in parts:
        if p == "rain": p = "rain_light"
        if p in SKY_CATS: sky = p
        elif p in OVERLAY_NAMES: ov = p
        else: raise SystemExit(f"unknown WEATHER value {p!r}: sky is {', '.join(SKY_CATS)}; overlay is {', '.join(OVERLAY_NAMES)} (or rain)")
    if sky and not ov and len(parts) == 1: ov = "none"     # WEATHER=clear means a clear sky with no fog/rain
    return sky, ov

def select(items, pattern=None, cams=None, view=None, density=None, split=None, seq_ids=None):
    out = []
    want = [x.strip() for x in (seq_ids or "").split(",") if x.strip()] if isinstance(seq_ids, str) else (seq_ids or [])
    pat = {"none": "groups"}.get(pattern, pattern) if pattern else None
    for sp in items:
        c = classify(sp)
        if want and sp["seq_id"] not in want: continue
        if pat and c["pattern"] != pat: continue
        if view and c["view"] != view: continue
        if density and c["density"] != density: continue
        if split and c["split"] != split: continue
        if cams == "field" and c["cams"] != "field": continue
        if cams == "trees" and c["cams"] != "trees": continue
        out.append(sp)
    if cams == "mixed":
        kinds = {cams_of(s) for s in out}
        if kinds != {"field", "trees"}:
            raise SystemExit("CAMS=mixed needs at least one field and one in-trees sequence (add PATTERN= or drop other filters)")
    return out

def filters_from_env(env=None):
    e = env or os.environ
    def g(*keys):
        for k in keys:
            v = e.get(k, "").strip()
            if v: return v
        return ""
    return dict(pattern=g("PATTERN"), cams=g("CAMS"), view=g("VIEW"), density=g("DENSITY"), split=g("SPLIT"), seq_ids=g("SEQ_IDS"))

def apply_overrides(sp, weather="", overlay="", distractors=""):
    """copy of sp with scheduled sky / overlay / distractor_level replaced when the user set them."""
    out = dict(sp); sky_o, ov_o = parse_weather(weather)
    if overlay: ov_o = overlay if overlay != "rain" else "rain_light"
    if sky_o: out["sky"] = sky_o
    if ov_o: out["overlay"] = ov_o
    if ov_o and ov_o.startswith("rain") and out["sky"] in ("clear", "dusk"): out["sky"] = "overcast"
    if distractors in ("few", "many", "none"): out["distractor_level"] = distractors
    elif distractors in ("on", "yes", "1", "true"):
        if out["distractor_level"] == "none": out["distractor_level"] = "few"
    if sky_o or ov_o:
        out["sky_overlay_override"] = dict(sky=out["sky"], overlay=out["overlay"], scheduled=dict(sky=sp["sky"], overlay=sp["overlay"]))
    return out

def has_select(f):
    return any(f.get(k) for k in ("pattern", "cams", "view", "density", "split"))

# ---------------- camera / pattern notes (from design_rig / design_motion in gen_fma_v2.py) ----------------
RIG_NOTES = textwrap.dedent("""\
  Camera rigs (every camera is a static 1-2 m tripod; 4 cameras per sequence, use NCAM=1..4):
    field  – up and horizon views, and horizon_split: tripods in the open field.
             up: typically 35-150 m out from the forest edge, heading often toward the trees
             (+-55 deg, sometimes any heading), pitch 15-60 deg (looking up).
             horizon: 45-220 m out, pitch 1-25 deg (level to slightly up).
             horizon_split: 40-160 m out, facing across the field (away from the near forest, +-25 deg),
             pitch 1-12 deg, looking at the far tree line where the swarm comes in.
    trees  – canopy views: tripods in forest clearings, 10-36 m behind the edge, at least 2.5 m from leaves and trunks.
             groups (edge_mode none): looking 5-30 deg up toward the tree line / out through gaps (most headings toward
             the field, some into the forest).
             through_trees: 10-35 m inside, looking out toward the field, heading +-35 deg of the edge
             normal, pitch -5 to +20 deg.
    In every rig cam0 is the reference, cam1 is the same tripod rotated (heading +-8-30 deg, pitch
    +-3-8 deg; horizon_split: heading +-8-20, pitch +1-4), cam2 a short baseline, cam3 a wide baseline
    (canopy: another spot still inside the forest).

  Swarm patterns:
    horizon_split  – one swarm enters over the far horizon, approaches, then splits into two groups.
    through_trees  – drones fly out of the forest between the trunks, below the crowns (no split / merge).
    along          – drones move along the forest edge, in front of the tree line.
    out_of         – drones start above the canopy and fly out over the field, descending a little.
    groups         – a volume in front of the cameras; groups may split, merge, or stay (random per sequence).

  Weather: sky (HDRI + sun) is clear, cloudy, overcast or dusk. Overlays (applied only to rgb, not to
  rgb_clean, depth or masks) are none, haze, fog, rain_light, rain_heavy.
""")

def table_rows(items):
    rows = []
    for i, sp in enumerate(items):
        c = classify(sp)
        rows.append((i, c["seq_id"], c["view"], c["pattern"], c["cams"], c["sky"], c["overlay"], c["density"], c["distractors"], c["split"], c["frames"]))
    return rows

def format_table(items, title=None):
    hdr = f"{'i':>3}  {'seq_id':<32} {'view':<8} {'pattern':<16} {'cams':<6} {'sky':<10} {'overlay':<12} {'dens':<8} {'dx':<6} {'split':<5} frames"
    lines = [title, hdr, "-" * len(hdr)] if title else [hdr, "-" * len(hdr)]
    for r in table_rows(items):
        lines.append(f"{r[0]:3d}  {r[1]:<32} {r[2]:<8} {r[3]:<16} {r[4]:<6} {r[5]:<10} {r[6]:<12} {r[7]:<8} {r[8]:<6} {r[9]:<5} {r[10]}")
    lines.append(f"{len(items)} sequence(s)")
    return "\n".join([x for x in lines if x is not None])

def list_text(items=None, **filt):
    items = items if items is not None else specs()
    if has_select(filt) or filt.get("seq_ids"): items = select(items, **{k: filt.get(k) for k in ("pattern", "cams", "view", "density", "split", "seq_ids")})
    opts = textwrap.dedent(f"""\
        Options (env or flags):
          PATTERN     {", ".join(PATTERNS)}
          CAMS        field (tripods in the open field), trees (tripods in the forest), mixed (both)
          VIEW        {", ".join(VIEWS)}
          DENSITY     {", ".join(DENS)}
          WEATHER     sky: {", ".join(SKY_CATS)}   overlay: {", ".join(OVERLAY_NAMES)}   or a pair: clear,fog
          OVERLAY     {", ".join(OVERLAY_NAMES)}
          DISTRACTORS on (default in test_video / small / run: few or many), few, many, none
          SEQ_IDS     comma-separated seq_id list (overrides the range / filters except WEATHER)
          ALL=1       with ./tools/run_preset.sh run: render every match, not only the first

        Presets:
          test_video  {", ".join(TEST_VIDEO)}
          small       {", ".join(SMALL)}
          full        all 72
          run         pick with PATTERN / CAMS / WEATHER / VIEW / DENSITY / SEQ_IDS
        """)
    return opts + "\n" + RIG_NOTES + "\n" + format_table(items)

def pick_ids(env=None, items=None):
    """ids for the `run` preset: SEQ_IDS if set, else the filter matches (first only, unless ALL=1)."""
    e = env or os.environ; items = items if items is not None else specs()
    f = filters_from_env(e)
    if f.get("seq_ids") and not has_select(f):
        return [x.strip() for x in f["seq_ids"].split(",") if x.strip()]
    hit = select(items, **f)
    if not hit: raise SystemExit("no sequences match those filters; run: ./tools/run_preset.sh list")
    if e.get("ALL", "").strip() in ("1", "yes", "true") or f.get("seq_ids"): return [s["seq_id"] for s in hit]
    return [hit[0]["seq_id"]]

def main(argv=None):
    p = argparse.ArgumentParser(add_help=True, description="List or pick data_collection_v2 sequences (no Isaac Sim needed).")
    p.add_argument("cmd", nargs="?", default="list", choices=["list", "pick", "table"])
    p.add_argument("--pattern", default=os.environ.get("PATTERN", ""))
    p.add_argument("--cams", default=os.environ.get("CAMS", ""))
    p.add_argument("--view", default=os.environ.get("VIEW", ""))
    p.add_argument("--density", default=os.environ.get("DENSITY", ""))
    p.add_argument("--split", default=os.environ.get("SPLIT", ""))
    p.add_argument("--seq-ids", default=os.environ.get("SEQ_IDS", ""))
    a = p.parse_args(argv)
    filt = dict(pattern=a.pattern or None, cams=a.cams or None, view=a.view or None, density=a.density or None, split=a.split or None, seq_ids=a.seq_ids or None)
    items = specs()
    if a.cmd == "pick":
        env = dict(os.environ)
        for k, v in [("PATTERN", a.pattern), ("CAMS", a.cams), ("VIEW", a.view), ("DENSITY", a.density), ("SPLIT", a.split), ("SEQ_IDS", a.seq_ids)]:
            if v: env[k] = v
        print(",".join(pick_ids(env, items))); return
    sel = select(items, **filt) if (has_select(filt) or filt["seq_ids"]) else items
    if a.cmd == "table": print(format_table(sel)); return
    print(list_text(items, **filt))

if __name__ == "__main__":
    main()
