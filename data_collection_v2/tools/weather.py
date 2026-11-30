"""Weather overlays applied to the clean render (numpy + OpenCV). Geometry, depth, masks and labels are not changed.
fog / haze: Koschmieder model on per-pixel range from the rendered depth: I = I0 * t + A * (1 - t), t = exp(-3.912 * range / visibility).
            Sky pixels (no depth) use a fixed transmission sky_t.
rain:       semi-transparent motion streaks in three depth layers (new streaks every frame), slight dimming / softening.
The overlay parameters per sequence are stored in meta.json -> weather."""
import math
import numpy as np, cv2

def sample(overlay, sky_cat, rng):
    p = dict(overlay=overlay)
    if overlay == "haze": p.update(visibility_m=float(rng.uniform(700, 2500)), sky_t=float(rng.uniform(0.55, 0.8)))
    elif overlay == "fog": p.update(visibility_m=float(rng.uniform(140, 420)), sky_t=float(rng.uniform(0.05, 0.25)))
    elif overlay == "rain_light": p.update(visibility_m=float(rng.uniform(1500, 3500)), sky_t=float(rng.uniform(0.6, 0.85)),
                                         streaks=int(rng.integers(400, 800)), length_px=[10, 28], alpha=float(rng.uniform(0.28, 0.4)), dim=float(rng.uniform(0.88, 0.95)))
    elif overlay == "rain_heavy": p.update(visibility_m=float(rng.uniform(350, 900)), sky_t=float(rng.uniform(0.25, 0.5)),
                                         streaks=int(rng.integers(1500, 2800)), length_px=[20, 60], alpha=float(rng.uniform(0.38, 0.55)), dim=float(rng.uniform(0.72, 0.85)), soften_sigma_px=0.7)
    if "streaks" in p: p.update(angle_deg=float(rng.uniform(-22, 22)))
    return p

PRESET = {"clear": (0.80, 0.85, 0.92), "cloudy": (0.82, 0.84, 0.87), "overcast": (0.78, 0.79, 0.80), "dusk": (0.92, 0.78, 0.66)}   # airlight tint (RGB, relative)

def airlight(img0, depth0, sky_cat):
    """one airlight colour per sequence (RGB 0-255), from the sky of the first reference frame if visible, else a preset tint."""
    f = img0.astype(np.float32); sky = ~np.isfinite(depth0) | (depth0 > 1e5); tint = np.array(PRESET.get(sky_cat, (0.8, 0.8, 0.8)), np.float32)
    lum = float(np.percentile(f.mean(2), 90))
    if sky.mean() > 0.02:
        s = f[sky].mean(0); g = s.mean(); A = 0.5 * s + 0.5 * g * tint / tint.mean()
    else: A = np.clip(lum, 110, 230) * tint / tint.max()
    return np.clip(A * 1.05, 60, 245)

def apply(img, depth, K, p, A, rng):
    if p["overlay"] == "none": return img
    Hh, Ww = depth.shape; I = img.astype(np.float32)
    if "visibility_m" in p:
        u, v = np.meshgrid(np.arange(Ww, dtype=np.float32), np.arange(Hh, dtype=np.float32))
        ray = np.sqrt(((u - K[0][2]) / K[0][0]) ** 2 + ((v - K[1][2]) / K[1][1]) ** 2 + 1.0)
        rng_m = np.where(np.isfinite(depth), depth, 0) * ray; sky = ~np.isfinite(depth) | (depth > 1e5)
        t = np.exp(-3.912 * rng_m / p["visibility_m"]); t[sky] = p["sky_t"]
        I = I * t[..., None] + np.asarray(A, np.float32)[None, None] * (1 - t[..., None])
    if "streaks" in p:
        I *= p["dim"]
        lay = np.zeros((Hh, Ww), np.float32); a = math.radians(90 + p["angle_deg"]); dx, dy = math.cos(a), math.sin(a)
        for frac, thick, lscale, blur in ((0.55, 1, 0.6, 0), (0.33, 1, 1.0, 0.7), (0.12, 2, 1.8, 1.2)):
            n = int(p["streaks"] * frac); L = rng.uniform(*p["length_px"], n) * lscale
            x = rng.uniform(-50, Ww + 50, n); y = rng.uniform(-50, Hh + 50, n); br = rng.uniform(0.5, 1.0, n)
            tmp = np.zeros_like(lay)
            for k in range(n):
                cv2.line(tmp, (int(x[k]), int(y[k])), (int(x[k] + dx * L[k]), int(y[k] + dy * L[k])), float(br[k]), thick, cv2.LINE_AA)
            if blur: tmp = cv2.GaussianBlur(tmp, (0, 0), blur)
            lay = np.maximum(lay, tmp)
        al = (p["alpha"] * lay)[..., None]; col = np.clip(0.55 * np.asarray(A, np.float32) + 0.45 * 255.0, 0, 255)
        I = I * (1 - al) + col[None, None] * al
        if p.get("soften_sigma_px"): I = cv2.GaussianBlur(I, (0, 0), p["soften_sigma_px"])
    return np.clip(I + 0.5, 0, 255).astype(np.uint8)
