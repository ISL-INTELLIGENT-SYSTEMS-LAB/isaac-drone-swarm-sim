# Trees: North Carolina Piedmont-style forest edge

The forest-field scene is a mixed forest along one side of a large open grass field. The trees follow how forest edges
and old fields look in the North Carolina Piedmont. Only the trees are generated from this model. The ground material,
meadow grass, dirt path and edge undergrowth are unchanged (see "What is not changed" below).

Layout code: `tools/trees_nc.py` (called by `tools/make_park.py`; output in `assets/park/park_layout.json`).
Rendering: `tools/gen_fma_v2.py` (PointInstancer, one prototype per species and leaf tint).

## Reference notes (qualitative)

- Old fields in the Piedmont go through grasses and broomsedge first. Pines (loblolly, shortleaf, Virginia) then come in
  and usually make up the first forest. Hardwoods grow up under the pines and slowly replace them; oak-hickory is the
  typical upland end state. A 40-year pine stand has a clear hardwood understory.
  Sources: Duke Forest, "Forest Succession", https://dukeforest.duke.edu/forest-environment/forest-succession/ ;
  Duke Forest, "Forest Cover Types & Communities", https://dukeforest.duke.edu/forest-environment/forest-covertypes-communities/ ;
  Bormann 1953, "Factors determining the role of loblolly pine and sweetgum in early old-field succession in the Piedmont of North Carolina", https://doi.org/10.2307/1948624
- Pine, pine-hardwood and upland hardwood are the main cover types (Duke Forest). Upland hardwood canopies are mostly
  oaks (white, northern / southern red, black, scarlet) and hickories, with dogwood, sourwood, blackgum and red maple below.
  Moist sites add tulip poplar, sweetgum, ash and red maple; sycamore grows along streams.
- Pure loblolly stands often have an open understory (Duke Forest). Sweetgum and red maple come in early under pines
  (USDA Forest Service, Loblolly Pine silvics, https://research.fs.usda.gov/download/treesearch/734.pdf).
- Eastern red cedar is a common pioneer in Piedmont old fields, fencerows, pastures and open woods edges
  (NC Parks flora account, https://auth1.dpr.ncparks.gov/flora/species_account.php?id=2843 ;
  USDA FEIS *Juniperus virginiana*, https://research.fs.usda.gov/feis/species-reviews/junvir).

## What the generator does

| Part | How |
|---|---|
| Stands | Low-frequency noise (about 260 m) splits the forest into pine-dominated stands, mixed hardwood stands and a mixed transition between them. |
| Species | 13 NVIDIA vegetation models: Yellow_Pine (stands in for the southern yellow pines), Red_Cedar, Black / Red / Shumard / Scarlet oak, Red and Sugar maple, American beech, Sycamore, White and Red ash, Fraxinus (small ash). |
| Layers | Canopy (oaks 15-27 m, pines 20-31 m), midstory (small hardwoods and cedars under the canopy) and a layered edge: cedars, young pines and small hardwoods in front of the taller trees. |
| Spacing | Dart throwing with a spacing that varies with two noise fields (0.7x to 1.9x the base spacing), so there are dense clumps and sparse patches. Pine stands are a little more open. 2-4-stem hardwood clumps are added. |
| Gaps | About 60 clearings: 9 tripod clearings 10-36 m behind the edge (radius 7-11 m, sky visible above), tree-fall gaps across the forest, and gaps in the far tree lines. No trunk stands within a clearing's radius plus 5 m. |
| Field trees | 9 open-grown trees (oaks, a pine or cedar) along the sides of the field or 20-35 m in front of the edge, with wide crowns. None stand in the middle of the field, where the horizon_split cameras look. |
| Per tree | Height (per species and layer), yaw, crown width factor 0.82-1.18 (wider in the field), lean up to about 5 deg (edge trees lean towards the field), and one of 4 leaf tints (neutral, deep green, yellow-green, olive). |
| Neighbours | Trees of the same species within 9 m never share a leaf tint and get different heights. Neighbours of the same species are made less likely. |
| Summer leaves | Red_Oak ships autumn leaves and is rebound to green leaf materials (`SUMMER_LEAVES=1`). The Dogwood model has only red autumn leaves, so it is not used. White ash (yellow-turning) and sycamore (browner) are kept rare as late-summer accents. |

Leaf tints are 4 copies of each species prototype, each with an OmniPBR `diffuse_tint` on its leaf shaders
(`TREE_TINTS=1..4`, default 4). Bark is not tinted. Non-OmniPBR leaf materials are left as they are, and the run log lists them.

## In-trees cameras

Cameras in the trees (`CAMS=trees`, view `canopy`) stand in the tripod clearings:
- every in-trees camera keeps at least `FOLIAGE_CLEAR_M` (default 2.5 m) from any crown or trunk;
- looking 5-30 deg up toward the tree line / out through gaps (most headings toward the field, some into the forest):
  cam0 keeps at least `SKY_OPEN_MIN` (default 0.12) of its view rays leaving the crowns within 90 m (`sky_open`).
  cam2 uses another spot in the same clearing; cam3 uses a neighbouring clearing or the same one;
- looking out (through_trees): the camera stands in a clearing near the edge and faces the field.
- `meta.json` / the rig record `placement.min_foliage_dist_m` and `placement.sky_open_frac_cam0`.

## What is not changed

The ground PBR masks (forest floor, leaf litter under crowns, path, dirt) and the edge undergrowth are still built from the
earlier fixed tree scatter in `make_park.py`. That keeps the field, grass and path exactly as they were. Inside the forest,
the leaf-litter pattern therefore does not follow the new trunks one-to-one. It is a forest floor either way.

## Limits

- The library has no sweetgum, tulip poplar or true loblolly / longleaf pine models. Yellow_Pine and the oaks / maples stand in for them.
- Tint variants are per prototype, not continuous per instance (4 tints x 13 species = 52 prototypes).
- Crown sizes used for keep-out and camera checks are cylinders from the model bounding boxes, not the real foliage.
