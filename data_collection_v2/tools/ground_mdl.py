"""Ground material: an MDL material that blends six CC0 Poly Haven PBR scans (albedo, normal, roughness, height) by the scene masks.

Layers (tile = the scan's real size in metres, see tools/fetch_ground_textures.py):
  sparse_grass (meadow soil under the grass), withered_grass (dry thatch), brown_mud_leaves_01 (weedy dirt: path shoulders and the few
  bare spots), forest_ground_04 (the worn dirt path), forest_leaves_02 + forest_leaves_04 (forest floor: moss / twigs / leaves, needles), darkened and slightly cooled so the floor reads as shaded leaf litter / duff, not pale sand. The meadow, weedy dirt and path layers are not darkened.
Masks: assets/ground/ground_mask.png (R path, G weedy dirt, B forest floor, A dry meadow; 4096 px over +-450 m, written by make_park.py).
Anti-repetition: every layer is sampled twice (second copy rotated, rescaled and offset) and the two are switched by a seamless noise
(assets/ground/ground_noise.png) with a height-aware transition; layers are blended by their height maps so the edges between grass
soil, dirt and litter are irregular and soft (no stamped decals); a 100 m scale noise varies the brightness.
write_mdl(dir, res) writes assets/ground/fma_ground.mdl for the texture resolution res (2k / 4k)."""
import os

LAYERS = [("sparse_grass", 2.0), ("withered_grass", 2.0), ("brown_mud_leaves_01", 1.3), ("forest_ground_04", 3.15), ("forest_leaves_02", 3.0), ("forest_leaves_04", 1.5)]

HEAD = """mdl 1.6;
import ::df::*;
import ::state::*;
import ::math::*;
import ::tex::*;
import ::anno::*;

struct gsample { float3 c; float3 n; float r; float h; };

float3 L3(uniform texture_2d t, float2 uv) { return tex::lookup_float3(t, uv, tex::wrap_repeat, tex::wrap_repeat); }
float4 L4(uniform texture_2d t, float2 uv) { return tex::lookup_float4(t, uv, tex::wrap_repeat, tex::wrap_repeat); }

gsample layer(uniform texture_2d td, uniform texture_2d tn, uniform texture_2d tr, uniform texture_2d th, float2 p, float tile, float sel, float rot)
{
    float cr = math::cos(rot);
    float sr = math::sin(rot);
    float2 ua = p / tile;
    float2 ub = float2(cr * p.x - sr * p.y, sr * p.x + cr * p.y) / (tile * 0.87) + float2(0.31, 0.67);
    float ha = L3(th, ua).x;
    float hb = L3(th, ub).x;
    float w = math::smoothstep(-0.15, 0.15, (sel - 0.5) * 2.5 + (hb - ha));
    float3 na = L3(tn, ua) * 2.0 - 1.0;
    float3 nb0 = L3(tn, ub) * 2.0 - 1.0;
    float3 nb = float3(cr * nb0.x + sr * nb0.y, -sr * nb0.x + cr * nb0.y, nb0.z);
    return gsample(math::lerp(L3(td, ua), L3(td, ub), w), math::lerp(na, nb, w), math::lerp(L3(tr, ua).x, L3(tr, ub).x, w), math::lerp(ha, hb, w));
}

gsample mixh(gsample a, gsample b, float m, float k)
{
    float t = math::smoothstep(-k, k, (m - 0.5) * 2.0 + (b.h - a.h) * 0.8);
    t = m <= 0.002 ? 0.0 : (m >= 0.998 ? 1.0 : t);
    return gsample(math::lerp(a.c, b.c, t), math::lerp(a.n, b.n, t), math::lerp(a.r, b.r, t), math::lerp(a.h, b.h, t));
}
"""

def _tex(name, kind, res, srgb=False):
    return f'texture_2d("./{name}_{kind}_{res}.jpg", ::tex::gamma_{"srgb" if srgb else "linear"})'

def mdl_text(res="2k"):
    rots = [0.61, 1.37, 2.11, 0.93, 2.57, 1.79]; sels = ["nz.x", "nz.y", "nz.x", "nz.y", "nz.x", "nz.y"]
    lines = []
    for i, ((nm, tile), rot, sel) in enumerate(zip(LAYERS, rots, sels)):
        lines.append(f"    gsample s{i} = layer({_tex(nm, 'diff', res, True)}, {_tex(nm, 'nor', res)}, {_tex(nm, 'rough', res)}, {_tex(nm, 'disp', res)}, p, {tile}, {sel}, {rot});")
    body = "\n".join(lines)
    return HEAD + f"""
export material fma_ground(
    uniform float size = 900.0 [[ anno::description("ground plane size (m), st 0..1 spans it") ]],
    uniform float normal_strength = 1.4
) = let {{
    float2 st = float2(state::texture_coordinate(0).x, state::texture_coordinate(0).y);
    float2 p = (st - 0.5) * size;
    float4 m = tex::lookup_float4(texture_2d("./ground_mask.png", ::tex::gamma_linear), st, tex::wrap_clamp, tex::wrap_clamp);
    float4 nz = L4(texture_2d("./ground_noise.png", ::tex::gamma_linear), p / 24.0);
    float4 nm = L4(texture_2d("./ground_noise.png", ::tex::gamma_linear), p / 101.0 + float2(0.5, 0.25));
{body}
    gsample s1d = gsample(s1.c * float3(0.58, 0.55, 0.50), s1.n, s1.r, s1.h);     // withered scan darkened to thatch under live grass
    gsample g1 = mixh(s0, s1d, m.w * (0.35 + 0.5 * nm.y), 0.35);
    gsample g2 = mixh(g1, s2, m.y, 0.3);
    gsample fo0 = mixh(s4, s5, nz.z, 0.35);
    gsample fo = gsample(fo0.c * float3(0.40, 0.36, 0.30), fo0.n, math::clamp(fo0.r + 0.08, 0.65, 1.0), fo0.h);   // NC leaf litter / duff: darker, less sandy, no sheen
    gsample g3 = mixh(g2, fo, m.z, 0.3);
    gsample g4 = mixh(g3, s3, m.x, 0.22);
    float3 col = g4.c * (0.86 + 0.28 * nm.w);
    float3 nt = math::normalize(float3(g4.n.x * normal_strength, g4.n.y * normal_strength, math::max(g4.n.z, 0.05)));
    float3 N = math::normalize(state::texture_tangent_u(0) * nt.x + state::texture_tangent_v(0) * nt.y + state::normal() * nt.z);
    float rr = math::clamp(g4.r, 0.6, 1.0);   // dry soil and leaf litter: no wet-looking sheen
    bsdf base_ = df::diffuse_reflection_bsdf(tint: color(col));
    bsdf spec_ = df::microfacet_ggx_smith_bsdf(roughness_u: rr * rr, roughness_v: rr * rr, tint: color(1.0), mode: df::scatter_reflect);
}} in material(
    surface: material_surface(scattering: df::fresnel_layer(ior: 1.45, weight: 1.0, layer: spec_, base: base_)),
    geometry: material_geometry(normal: N)
);
"""

def write_mdl(gdir, res="2k"):
    txt = mdl_text(res); path = os.path.join(gdir, "fma_ground.mdl")
    if not os.path.exists(path) or open(path).read() != txt:
        open(path, "w").write(txt)
    missing = [f"{nm}_{k}_{res}.jpg" for nm, _ in LAYERS for k in ("diff", "nor", "rough", "disp") if not os.path.exists(os.path.join(gdir, f"{nm}_{k}_{res}.jpg"))]
    missing += [f for f in ("ground_mask.png", "ground_noise.png") if not os.path.exists(os.path.join(gdir, f))]
    return path, missing

def bind_material(stage, path, mdl_path):
    from pxr import UsdShade, Sdf
    mat = UsdShade.Material.Define(stage, path); sh = UsdShade.Shader.Define(stage, path + "/Shader")
    sh.SetSourceAsset(Sdf.AssetPath(mdl_path.replace("\\", "/")), "mdl"); sh.SetSourceAssetSubIdentifier("fma_ground", "mdl")
    out = sh.CreateOutput("out", Sdf.ValueTypeNames.Token)
    for o in (mat.CreateSurfaceOutput("mdl"), mat.CreateDisplacementOutput("mdl"), mat.CreateVolumeOutput("mdl")): o.ConnectToSource(out)
    return mat
