"""D5: small U-Net (ResNet34 encoder, 2 heads: occupancy logits + density) trained on counting_v1 still frames (read only).
Targets: occupancy = instance mask > 0; density = unit Gaussian (sigma 2 px) at each visible drone centre (sums to the visible count), scaled by S."""
import os, sys, json, time, pickle, random, math, argparse
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
import segmentation_models_pytorch as smp
DS = os.environ.get('D5_DATASET', os.path.join('..', 'data_collection_v1', 'datasets', 'counting_v1'))  # counting_v1 (gen_counting)
OUT = os.environ.get('D5_OUT', os.path.join('runs', 'd5')); os.makedirs(OUT, exist_ok=True)
S = 100.0; SIG = 2.0; W, H = 1280, 720
cv2.setNumThreads(1)

def load_index():
    p = os.path.join(OUT, 'train_index.pkl')
    if os.path.exists(p): return pickle.load(open(p, 'rb'))
    sp = json.load(open(os.path.join(DS, 'split.json')))['split']; idx = {}
    for fn in sorted(os.listdir(os.path.join(DS, 'ann'))):
        fid = int(fn[:-5]); a = json.load(open(os.path.join(DS, 'ann', fn)))
        pts = np.array([d['center_px'] for d in a['drones'] if (d.get('mask_px') or 0) >= 1 and d.get('center_px')], np.float32).reshape(-1, 2)
        idx[fid] = dict(pts=pts, n_vis=a['n_visible_ge1px'], split=sp.get(str(fid)), w=a['width'], h=a['height'])
    pickle.dump(idx, open(p, 'wb')); return idx

def density_map(pts, h, w):
    d = np.zeros((h, w), np.float32)
    if len(pts):
        x = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1); y = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
        np.add.at(d, (y, x), 1.0)
    return cv2.GaussianBlur(d, (13, 13), SIG, borderType=cv2.BORDER_CONSTANT)

def read(fid):
    img = cv2.imread(os.path.join(DS, 'images', f'{fid:06d}.jpg'), cv2.IMREAD_COLOR)[:, :, ::-1]
    m = cv2.imread(os.path.join(DS, 'masks', f'{fid:06d}.png'), cv2.IMREAD_UNCHANGED)
    return img, m

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255; STD = np.array([0.229, 0.224, 0.225], np.float32) * 255
def to_tensor(img): return torch.from_numpy(((img.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1).copy())

class TrainDS(torch.utils.data.Dataset):
    def __init__(self, idx, ids, crop=512, n=10**7): self.idx, self.ids, self.crop, self.n = idx, ids, crop, n
    def __len__(self): return self.n
    def __getitem__(self, i):
        rng = random.Random(i * 7919 + int(time.time() * 1000) % 100000)
        fid = rng.choice(self.ids); r = self.idx[fid]; img, m = read(fid); h, w = m.shape; c = self.crop; pts = r['pts']
        if len(pts) and rng.random() < 0.5:
            p = pts[rng.randrange(len(pts))]; cx = int(p[0]) + rng.randint(-c // 3, c // 3); cy = int(p[1]) + rng.randint(-c // 3, c // 3)
            x0 = int(np.clip(cx - c // 2, 0, w - c)); y0 = int(np.clip(cy - c // 2, 0, h - c))
        else:
            x0 = rng.randint(0, w - c); y0 = rng.randint(0, h - c)
        img = img[y0:y0 + c, x0:x0 + c].astype(np.float32); occ = (m[y0:y0 + c, x0:x0 + c] > 0).astype(np.float32)
        lp = pts - np.array([x0, y0], np.float32); lp = lp[(lp[:, 0] >= -0.5) & (lp[:, 0] < c - 0.5) & (lp[:, 1] >= -0.5) & (lp[:, 1] < c - 0.5)] if len(pts) else pts
        den = density_map(lp, c, c)
        if rng.random() < 0.5: img, occ, den = img[:, ::-1], occ[:, ::-1], den[:, ::-1]
        # photometric jitter (incl. desaturation / darkening to cover muted dark drones)
        a = rng.uniform(0.7, 1.3); b = rng.uniform(-25, 25); img = img * a + b
        if rng.random() < 0.35: g = img.mean(2, keepdims=True); s = rng.uniform(0.0, 0.6); img = g + s * (img - g)
        if rng.random() < 0.3: img = 255.0 * (np.clip(img, 0, 255) / 255.0) ** rng.uniform(0.7, 1.5)
        if rng.random() < 0.2: img = cv2.GaussianBlur(img, (3, 3), rng.uniform(0.3, 0.8))
        img = np.clip(img, 0, 255)
        return to_tensor(img), torch.from_numpy(np.ascontiguousarray(occ))[None], torch.from_numpy(np.ascontiguousarray(den) * S)[None]

class ValDS(torch.utils.data.Dataset):
    def __init__(self, idx, ids): self.idx, self.ids = idx, ids
    def __len__(self): return len(self.ids)
    def __getitem__(self, i):
        fid = self.ids[i]; img, m = read(fid); h, w = m.shape; ph = (32 - h % 32) % 32
        img = np.pad(img, ((0, ph), (0, 0), (0, 0)), mode='reflect'); occ = np.pad((m > 0).astype(np.float32), ((0, ph), (0, 0)))
        den = np.pad(density_map(self.idx[fid]['pts'], h, w), ((0, ph), (0, 0)))
        return to_tensor(img), torch.from_numpy(occ)[None], torch.from_numpy(den * S)[None]

def build(): return smp.Unet('resnet34', encoder_weights='imagenet', classes=2)

def loss_fn(out, occ, den):
    lo = out[:, :1].float(); ld = out[:, 1:].float()
    bce = F.binary_cross_entropy_with_logits(lo, occ, pos_weight=torch.tensor(10.0, device=lo.device))
    p = torch.sigmoid(lo); inter = (p * occ).sum((1, 2, 3)); dice = 1 - ((2 * inter + 1) / (p.sum((1, 2, 3)) + occ.sum((1, 2, 3)) + 1)).mean()
    mse = F.mse_loss(ld, den); cnt = (ld.sum((1, 2, 3)) - den.sum((1, 2, 3))).abs().mean() / S
    return bce + 0.5 * dice + mse + 0.01 * cnt, dict(bce=bce.item(), dice=dice.item(), mse=mse.item(), cnt=cnt.item())

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--iters', type=int, default=20000); ap.add_argument('--bs', type=int, default=8); ap.add_argument('--crop', type=int, default=512)
    ap.add_argument('--val_every', type=int, default=1000); ap.add_argument('--val_n', type=int, default=0); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--lr', type=float, default=4e-4); ap.add_argument('--tag', default='run'); ap.add_argument('--max_min', type=float, default=100)
    a = ap.parse_args(); torch.backends.cudnn.benchmark = True; t0 = time.time()
    idx = load_index(); tr = sorted(k for k, v in idx.items() if v['split'] == 'train'); va = sorted(k for k, v in idx.items() if v['split'] == 'val')
    if a.val_n: va = va[:: max(1, len(va) // a.val_n)][:a.val_n]
    print(f'index {len(idx)} frames; train {len(tr)} val {len(va)} (test split unused); prep {time.time()-t0:.0f}s', flush=True)
    dl = torch.utils.data.DataLoader(TrainDS(idx, tr, a.crop), batch_size=a.bs, num_workers=a.workers, pin_memory=True, persistent_workers=True, prefetch_factor=4)
    vl = torch.utils.data.DataLoader(ValDS(idx, va), batch_size=2, num_workers=0)
    net = build().cuda(); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.iters, pct_start=0.05)
    scaler = torch.amp.GradScaler(); best = 1e9; it = 0; hist = []; tl = time.time(); run = {}
    ck = os.path.join(OUT, f'unet_{a.tag}_best.pt')
    for x, occ, den in dl:
        x, occ, den = x.cuda(non_blocking=True), occ.cuda(non_blocking=True), den.cuda(non_blocking=True)
        with torch.autocast('cuda', dtype=torch.float16): out = net(x)
        L, parts = loss_fn(out, occ, den); opt.zero_grad(set_to_none=True); scaler.scale(L).backward(); scaler.step(opt); scaler.update(); sched.step(); it += 1
        for k, v in parts.items(): run[k] = run.get(k, 0) * 0.98 + v * 0.02
        if it % 100 == 0: print(f'it {it} loss {L.item():.4f} ' + ' '.join(f'{k} {v:.4f}' for k, v in run.items()) + f' {100/(time.time()-tl):.2f} it/s mem {torch.cuda.max_memory_allocated()/2**30:.1f}G', flush=True); tl = time.time()
        stop = it >= a.iters or (time.time() - t0) / 60 > a.max_min
        if it % a.val_every == 0 or stop:
            net.eval(); vs = 0; n = 0; ce = []; I = U = 0
            with torch.no_grad():
                for vx, vo, vd in vl:
                    vx, vo, vd = vx.cuda(), vo.cuda(), vd.cuda()
                    with torch.autocast('cuda', dtype=torch.float16): vout = net(vx)
                    vL, _ = loss_fn(vout, vo, vd); vs += vL.item() * len(vx); n += len(vx)
                    ce += ((F.relu(vout[:, 1:].float()).sum((1, 2, 3)) - vd.sum((1, 2, 3))) / S).cpu().tolist()
                    pb = vout[:, :1].float() > 0; I += (pb & (vo > 0.5)).sum().item(); U += (pb | (vo > 0.5)).sum().item()
            vs /= n; rec = dict(it=it, min=(time.time() - t0) / 60, val_loss=vs, val_count_mae=float(np.mean(np.abs(ce))), val_count_bias=float(np.mean(ce)), val_occ_iou=I / max(U, 1)); hist.append(rec)
            if vs < best: best = vs; torch.save(dict(model=net.state_dict(), it=it, val=rec, arch='smp.Unet resnet34 classes=2 (occ logits, density*S)', S=S, sigma=SIG), ck); rec['best'] = True
            print('VAL', json.dumps(rec), flush=True); json.dump(dict(args=vars(a), hist=hist, n_train=len(tr), n_val=len(va)), open(os.path.join(OUT, f'train_{a.tag}_hist.json'), 'w'), indent=1); net.train()
        if stop: break
    print(f'done {it} iters in {(time.time()-t0)/60:.1f} min, best val {best:.4f}', flush=True)
if __name__ == '__main__': main()

