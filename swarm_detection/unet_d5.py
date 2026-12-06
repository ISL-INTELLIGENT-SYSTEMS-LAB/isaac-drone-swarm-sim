"""D5 occupancy / density U-Net (ResNet34 encoder, 2 output channels: occupancy logits, density x S).
Inference helpers. The checkpoint is not in the repo (see README)."""
import os, time
import numpy as np, cv2, torch, torch.nn.functional as F
import segmentation_models_pytorch as smp

MEAN = np.array([0.485, 0.456, 0.406], np.float32) * 255
STD = np.array([0.229, 0.224, 0.225], np.float32) * 255


def build():
    return smp.Unet('resnet34', encoder_weights=None, classes=2)


def to_tensor(img_rgb):
    return torch.from_numpy(((img_rgb.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1).copy())


def load_net(ckpt, device='cuda'):
    st = torch.load(ckpt, map_location='cpu')
    net = build(); net.load_state_dict(st['model']); net = net.to(device).eval()
    return net, float(st['S'])


@torch.no_grad()
def infer_frame(net, S, img_rgb, device='cuda'):
    """img_rgb HxWx3 uint8 (H=720). Returns occupancy prob (HxW float32) and density (HxW float32, sums to ~count)."""
    h = img_rgb.shape[0]; pad = (-h) % 32
    x = to_tensor(np.pad(img_rgb, ((0, pad), (0, 0), (0, 0)), mode='reflect'))[None].to(device)
    with torch.autocast('cuda', dtype=torch.float16, enabled=device.startswith('cuda')):
        o = net(x)
    o = o[0, :, :h].float(); p = torch.sigmoid(o[0]); d = F.relu(o[1]) / S
    return p.cpu().numpy(), d.cpu().numpy()


def infer_seq(net, S, seq_dir, n=None, cam='cam0'):
    """Run the U-Net on every frame of <seq_dir>/<cam>/rgb/*.jpg. Returns occ (uint8, x255), den (float16), speed."""
    rgb_dir = os.path.join(seq_dir, cam, 'rgb')
    files = sorted(f for f in os.listdir(rgb_dir) if f.endswith('.jpg'))[:n]
    first = cv2.imread(os.path.join(rgb_dir, files[0])); h, w = first.shape[:2]
    occ = np.zeros((len(files), h, w), np.uint8); den = np.zeros((len(files), h, w), np.float16); tms = []
    for k, fn in enumerate(files):
        img = cv2.imread(os.path.join(rgb_dir, fn))[:, :, ::-1]
        torch.cuda.synchronize(); t0 = time.perf_counter()
        p, d = infer_frame(net, S, img)
        torch.cuda.synchronize(); tms.append(time.perf_counter() - t0)
        occ[k] = np.round(p * 255).astype(np.uint8); den[k] = d.astype(np.float16)
    ms = float(np.mean(tms[3:]) * 1000)
    return occ, den, dict(infer_ms=ms, infer_fps=1000.0 / ms, n=len(files))
