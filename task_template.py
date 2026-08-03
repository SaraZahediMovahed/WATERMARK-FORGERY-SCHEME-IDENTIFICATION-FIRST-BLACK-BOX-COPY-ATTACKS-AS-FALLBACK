from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter
from scipy.signal import wiener as wiener_filter
from tqdm import tqdm


NUM_TARGETS = 200
NUM_WM = 8
SOURCES_PER_WM = 25
PNG_RE = re.compile(r"^(\d+)\.png$", re.IGNORECASE)


def assignment_batch_for_wm(wm_id: int) -> tuple[int, int]:
    """WM_1 -> 1..25, WM_2 -> 26..50, ..., WM_8 -> 176..200."""
    start = (wm_id - 1) * SOURCES_PER_WM + 1
    return start, start + SOURCES_PER_WM - 1


def group_reference_path(clean_dir: Path, wm_id: int) -> Path:
    start, _end = assignment_batch_for_wm(wm_id)
    return numbered_pngs(clean_dir, start, start)[0]



#helpers
def load_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def save_rgb(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr8 = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(arr8, mode="RGB").save(path)


def resize_to(arr: np.ndarray, h: int, w: int) -> np.ndarray:
    if arr.shape[0] == h and arr.shape[1] == w:
        return arr.astype(np.float32)
    img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8))
    img = img.resize((w, h), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def natural_key(path: Path) -> tuple[int, str]:
    match = PNG_RE.match(path.name)
    return (int(match.group(1)), path.name) if match else (10**9, path.name)


def numbered_pngs(folder: Path, start: int | None = None, end: int | None = None) -> list[Path]:
    paths = []
    for path in folder.glob("*.png"):
        match = PNG_RE.match(path.name)
        if not match:
            continue
        idx = int(match.group(1))
        if start is not None and idx < start:
            continue
        if end is not None and idx > end:
            continue
        paths.append(path)
    return sorted(paths, key=natural_key)


def find_source_pngs(watermarked_sources_root: Path, wm_id: int) -> list[Path]:
    for name in (f"WM_{wm_id}", f"wm_{wm_id}", f"WM{wm_id}", f"wm{wm_id}"):
        candidate = watermarked_sources_root / name
        if candidate.is_dir():
            pngs = sorted(candidate.glob("*.png"))
            if pngs:
                return pngs
    flat = sorted(watermarked_sources_root.glob(f"WM_{wm_id}*.png"))
    if flat:
        return flat
    raise FileNotFoundError(f"No source PNGs found for WM_{wm_id} under {watermarked_sources_root}")


def choose_common_shape(images: list[np.ndarray]) -> tuple[int, int]:
    counts: dict[tuple[int, int], int] = {}
    for img in images:
        shape = (img.shape[0], img.shape[1])
        counts[shape] = counts.get(shape, 0) + 1
    return max(counts, key=lambda s: (counts[s], s[0] * s[1]))



KUTTER_WINDOW = 5                  
KUTTER_ALPHA = 1.0                 
KUTTER_MAX_DELTA = 8.0 / 255.0    
YANG_STRENGTH = 1.0


def sign_consistency(sources: list[np.ndarray], sigma: float = 1.2) -> tuple[float, float]:
    n = len(sources)
    residuals = []
    for img in sources:
        base = np.stack([gaussian_filter(img[..., c], sigma=sigma) for c in range(3)], axis=-1)
        residuals.append(img - base)
    stack = np.stack(residuals, axis=0)
    mean_sign = np.sign(stack).mean(axis=0)
    raw = float(np.mean(np.abs(mean_sign)))
    baseline = float(np.sqrt(2.0 / (np.pi * n)))
    return raw, baseline


SIGNAL_STRENGTH_CEILING = 0.5

def signal_strength_multipliers(
    consistencies: dict[int, tuple[float, float]], floor: float = 0.15, ceiling: float = SIGNAL_STRENGTH_CEILING
) -> dict[int, float]:
    excess = {wm: max(0.0, raw - baseline) for wm, (raw, baseline) in consistencies.items()}
    max_excess = max(excess.values())
    if max_excess < 1e-6:
        return {wm: ceiling for wm in excess}
    return {wm: floor + (ceiling - floor) * (e / max_excess) for wm, e in excess.items()}


def kutter_predict_watermark(img: np.ndarray) -> np.ndarray:
    out = np.empty_like(img)
    for c in range(3):
        filtered = wiener_filter(img[..., c], mysize=KUTTER_WINDOW)
        out[..., c] = np.nan_to_num(filtered, nan=img[..., c])
    return img - out

#avg per src water mark pred
def kutter_copy_attack(sources: list[np.ndarray]) -> np.ndarray:
    stack = np.stack([kutter_predict_watermark(s) for s in sources], axis=0)
    return stack.mean(axis=0).astype(np.float32)


def local_variance(gray: np.ndarray, window: int = KUTTER_WINDOW) -> np.ndarray:
    mean = uniform_filter(gray, size=window)
    mean_sq = uniform_filter(gray ** 2, size=window)
    return np.clip(mean_sq - mean ** 2, 0.0, None)


def kutter_nvf_weight(target: np.ndarray) -> np.ndarray:
    gray = target.mean(axis=2)
    var = local_variance(gray)
    theta = 100.0 / (var.max() + 1e-8)          # Eq. 17
    nvf = 1.0 / (1.0 + theta * var)              # Eq. 18
    lum = gray                                   # "local luminance", Sec. 5
    W = ((1.0 - nvf) * KUTTER_ALPHA + nvf * (1.0 - KUTTER_ALPHA)) * lum  # Eq. 20
    return W[..., None].astype(np.float32)

#target' = target + beta * W * sign(w_hat)
def kutter_embed(target: np.ndarray, w_hat: np.ndarray) -> np.ndarray:
    W = kutter_nvf_weight(target)
    beta = KUTTER_MAX_DELTA / (float(W.max()) + 1e-8)
    return beta * W * np.sign(w_hat)


def yang_extract_pattern(mean_watermarked: np.ndarray, mean_clean_reference: np.ndarray) -> np.ndarray:
    return (mean_watermarked - mean_clean_reference).astype(np.float32)


def compute_clean_reference_means(clean_dir: Path, shapes_needed: set[tuple[int, int]]) -> dict[tuple[int, int], np.ndarray]:
    sums = {shape: np.zeros((shape[0], shape[1], 3), dtype=np.float64) for shape in shapes_needed}
    count = 0
    for path in tqdm(numbered_pngs(clean_dir, 1, NUM_TARGETS), desc="Yang: averaging clean reference set"):
        img = load_rgb(path)
        for shape in shapes_needed:
            sums[shape] += resize_to(img, shape[0], shape[1])
        count += 1
    if count == 0:
        raise FileNotFoundError(f"No numbered clean target PNGs found in {clean_dir}")
    return {shape: (s / count).astype(np.float32) for shape, s in sums.items()}


PREF_CKPT_URL = "https://dl.fbaipublicfiles.com/wmforger/convnext_pref_model.pth"
PREF_CKPT_PATH = Path(__file__).resolve().parent / ".cache" / "convnext_pref_model.pth"
PREF_NO_SIGNAL_EXCESS = 0.02       
PREF_NUM_STEPS = 40                 
PREF_LR = 0.05                      
PREF_BATCH_SIZE = 4
PREF_MAX_SOURCES = 8                
PREF_TIME_BUDGET_SECONDS = 3600.0   
PREF_MAX_DELTA = 10.0 / 255.0       

def _pref_ensure_checkpoint() -> Path:
    if not PREF_CKPT_PATH.is_file():
        import urllib.request

        PREF_CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"[pref] downloading pretrained checkpoint (~130MB) to {PREF_CKPT_PATH} ...")
        urllib.request.urlretrieve(PREF_CKPT_URL, PREF_CKPT_PATH)
    return PREF_CKPT_PATH


def _build_pref_model():
    import torch
    import torch.nn as nn

    class LayerNorm(nn.Module):
        def __init__(self, normalized_shape, eps=1e-6, data_format="channels_first"):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(normalized_shape))
            self.bias = nn.Parameter(torch.zeros(normalized_shape))
            self.eps = eps
            self.data_format = data_format
            self.normalized_shape = (normalized_shape,)

        def forward(self, x):
            if self.data_format == "channels_last":
                return nn.functional.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            return self.weight[:, None, None] * x + self.bias[:, None, None]

    class GRN(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.gamma = nn.Parameter(torch.zeros(1, 1, 1, dim))
            self.beta = nn.Parameter(torch.zeros(1, 1, 1, dim))

        def forward(self, x):
            gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True)
            nx = gx / (gx.mean(dim=-1, keepdim=True) + 1e-6)
            return self.gamma * (x * nx) + self.beta + x

    class Block(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
            self.norm = LayerNorm(dim, eps=1e-6, data_format="channels_last")
            self.pwconv1 = nn.Linear(dim, 4 * dim)
            self.act = nn.GELU()
            self.grn = GRN(4 * dim)
            self.pwconv2 = nn.Linear(4 * dim, dim)
            self.drop_path = nn.Identity()

        def forward(self, x):
            inp = x
            x = self.dwconv(x)
            x = x.permute(0, 2, 3, 1).contiguous()
            x = self.norm(x)
            x = self.pwconv1(x)
            x = self.act(x)
            x = self.grn(x)
            x = self.pwconv2(x)
            x = x.permute(0, 3, 1, 2).contiguous()
            return inp + self.drop_path(x)

    class ConvNeXtV2(nn.Module):
        def __init__(self, depths=(3, 3, 9, 3), dims=(96, 192, 384, 768)):
            super().__init__()
            self.downsample_layers = nn.ModuleList()
            self.downsample_layers.append(nn.Sequential(
                nn.Conv2d(3, dims[0], kernel_size=4, stride=4),
                LayerNorm(dims[0], eps=1e-6, data_format="channels_first"),
            ))
            for i in range(3):
                self.downsample_layers.append(nn.Sequential(
                    LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                    nn.Conv2d(dims[i], dims[i + 1], kernel_size=2, stride=2),
                ))
            self.stages = nn.ModuleList()
            for i in range(4):
                self.stages.append(nn.Sequential(*[Block(dims[i]) for _ in range(depths[i])]))

        def forward(self, x):
            for down, stage in zip(self.downsample_layers, self.stages):
                x = down(x)
                x = stage(x)
            return x

    class Upsample(nn.Module):
        def __init__(self, channels):
            super().__init__()
            self.upsample_block = nn.Sequential(
                nn.Upsample(scale_factor=1, mode="bilinear", align_corners=False),
                nn.ReflectionPad2d(1),
                nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=0, bias=False),
                LayerNorm(channels, data_format="channels_first"),
                nn.GELU(),
            )

        def forward(self, x):
            return self.upsample_block(x)

    class PixelDecoder(nn.Module):
        def __init__(self, embed_dim=768):
            super().__init__()
            self.output_upscaling = nn.Sequential(Upsample(embed_dim))
            self.linear = nn.Linear(embed_dim, 1)

        def forward(self, x):
            x = self.output_upscaling(x)
            x = x.mean(dim=[-2, -1])
            return self.linear(x)

    class PreferenceModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.convnext = ConvNeXtV2()
            self.pixel_decoder = PixelDecoder()

        def forward(self, imgs):
            x = imgs * 2 - 1
            x = self.convnext(x)
            return self.pixel_decoder(x)

    model = PreferenceModel()
    ckpt_path = _pref_ensure_checkpoint()
    state_dict = torch.load(ckpt_path, weights_only=True, map_location="cpu")["model"]
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def pref_extract_pattern(sources: list[np.ndarray], wm_id: int) -> np.ndarray | None:
    try:
        import torch
    except Exception as exc:
        print(f"[pref] torch unavailable ({exc}); skipping preference-model estimator for WM_{wm_id}.")
        return None

    import time

    model = _build_pref_model()
    device = "cpu"
    input_size = 768
    subset = sources[: max(1, PREF_MAX_SOURCES)]
    native_shapes = [im.shape[:2] for im in subset]

    def to_input(img: np.ndarray) -> np.ndarray:
        return resize_to(img, input_size, input_size)

    deadline = time.time() + PREF_TIME_BUDGET_SECONDS
    residuals: list[np.ndarray] = []
    n_batches = (len(subset) + PREF_BATCH_SIZE - 1) // PREF_BATCH_SIZE
    for bi, start in enumerate(range(0, len(subset), PREF_BATCH_SIZE)):
        if time.time() > deadline:
            print(f"[pref][WM_{wm_id}] time budget exhausted, skipping remaining {n_batches - bi} batch(es)")
            break
        chunk = subset[start : start + PREF_BATCH_SIZE]
        chunk_shapes = native_shapes[start : start + PREF_BATCH_SIZE]
        print(f"[pref][WM_{wm_id}] batch {bi + 1}/{n_batches} ({len(chunk)} images, up to {PREF_NUM_STEPS} steps, cpu)")
        batch = np.stack([to_input(im) for im in chunk], axis=0)
        x = torch.from_numpy(batch.transpose(0, 3, 1, 2)).float().to(device)
        delta = torch.zeros_like(x, requires_grad=True)
        optim = torch.optim.SGD([delta], lr=PREF_LR)
        steps_done = 0
        for step in tqdm(range(PREF_NUM_STEPS), desc=f"[pref][WM_{wm_id}]   steps", mininterval=2.0):
            optim.zero_grad()
            forged = (x + delta).clamp(0.0, 1.0)
            out = model(forged)
            loss = -out.mean(dim=tuple(range(1, out.ndim))).sum()
            loss.backward()
            optim.step()
            steps_done = step + 1
        cleaned = (x + delta).clamp(0.0, 1.0).detach().cpu().numpy().transpose(0, 2, 3, 1)
        for i, (h, w) in enumerate(chunk_shapes):
            cleaned_native = resize_to(cleaned[i], h, w)
            residuals.append(chunk[i].astype(np.float32) - cleaned_native)

    if not residuals:
        print(f"[pref][WM_{wm_id}] no residuals recovered before time budget; skipping.")
        return None
    stack = np.stack(residuals, axis=0)
    template = stack.mean(axis=0)
    template = template - template.mean(axis=(0, 1), keepdims=True)
    return template.astype(np.float32)



def forge_image(
    target: np.ndarray,
    delta_yang: np.ndarray,
    delta_kutter: np.ndarray,
    strength_multiplier: float = 1.0,
    delta_pref: np.ndarray | None = None,
) -> np.ndarray:
    h, w, _ = target.shape

    if delta_pref is not None:
        delta_pref_r = resize_to(delta_pref, h, w)
        scale = PREF_MAX_DELTA / (float(np.max(np.abs(delta_pref_r))) + 1e-8)
        combined = scale * delta_pref_r
        forged = np.clip(target + combined, 0.0, 1.0)
        return forged.astype(np.float32)

    delta_yang_r = resize_to(delta_yang, h, w)
    delta_kutter_r = resize_to(delta_kutter, h, w)

    kutter_term = kutter_embed(target, delta_kutter_r)
    combined = strength_multiplier * (YANG_STRENGTH * delta_yang_r + kutter_term)
    forged = np.clip(target + combined, 0.0, 1.0)
    return forged.astype(np.float32)

KNOWN_SCHEME_CANDIDATES = [
    ("dwtDct", [8, 16, 24, 32, 40, 48, 56, 64], {}),
    ("dwtDctSvd", [8, 16, 24, 32, 40, 48, 56, 64], {}),
    ("rivaGan", [32], {}),
]
KNOWN_SCHEME_MATCH_EXCESS = 0.15
KNOWN_SCHEME_MIN_ROUND_TRIP_FIDELITY = 0.9


def _iw_load_bgr(path: Path, min_side: int = 256):
    import cv2

    img = cv2.imread(str(path))
    h, w = img.shape[:2]
    if h < min_side or w < min_side:
        scale = min_side / min(h, w)
        img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))))
    return img


def _iw_decode_bits(paths: list[Path], method: str, length: int, configs: dict) -> np.ndarray | None:
    from imwatermark import WatermarkDecoder

    decoder = WatermarkDecoder("bits", length)
    bits_list = []
    for p in paths:
        try:
            bits_list.append(decoder.decode(_iw_load_bgr(p), method, **configs))
        except Exception:
            return None
    return np.array(bits_list)


def known_scheme_available() -> bool:
    try:
        import cv2  # noqa: F401
        from imwatermark import WatermarkDecoder, WatermarkEncoder

        WatermarkDecoder.loadModel()
        WatermarkEncoder.loadModel()
        return True
    except Exception as exc:
        print(f"[known-scheme] unavailable ({exc}); skipping identification, using estimation for all groups.")
        return False


def _validate_round_trip(
    method: str, length: int, configs: dict, reference_image, trials: int = 10
) -> float:
    import cv2
    from imwatermark import WatermarkDecoder, WatermarkEncoder

    rng = np.random.default_rng(0)
    fidelities = []
    for _ in range(trials):
        test_msg = rng.integers(0, 2, size=length).tolist()
        encoder = WatermarkEncoder()
        encoder.set_watermark("bits", test_msg)
        watermarked = encoder.encode(reference_image, method, **configs)
        decoder = WatermarkDecoder("bits", length)
        recovered = decoder.decode(watermarked, method, **configs)
        fidelities.append(float(np.mean(np.array(recovered).astype(int) == np.array(test_msg))))
    return float(np.mean(fidelities))


def known_scheme_baselines(clean_sample_paths: list[Path]) -> dict[tuple, float]:
    
    baselines = {}
    for method, lengths, configs in KNOWN_SCHEME_CANDIDATES:
        key_cfg = tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in configs.items()))
        for length in lengths:
            arr = _iw_decode_bits(clean_sample_paths, method, length, configs)
            if arr is None:
                continue
            majority = (arr.mean(axis=0) > 0.5).astype(int)
            baselines[(method, length, key_cfg)] = float((arr == majority).mean())
    return baselines


def detect_known_scheme(
    source_paths: list[Path], baselines: dict[tuple, float], reference_image
) -> tuple[str, list[int], dict, float] | None:
    
    per_candidate_best: dict[tuple, tuple[list[int], dict, float, float]] = {}
    for method, lengths, configs in KNOWN_SCHEME_CANDIDATES:
        key_cfg = tuple(sorted((k, tuple(v) if isinstance(v, list) else v) for k, v in configs.items()))
        chosen = None
        fallback = None
        for length in sorted(lengths):
            baseline = baselines.get((method, length, key_cfg))
            if baseline is None:
                continue
            arr = _iw_decode_bits(source_paths, method, length, configs)
            if arr is None:
                continue
            majority = (arr.mean(axis=0) > 0.5).astype(int)
            agreement = float((arr == majority).mean())
            excess = agreement - baseline
            if excess < KNOWN_SCHEME_MATCH_EXCESS:
                continue
            is_trivial = bool(np.all(majority == majority[0]))
            if not is_trivial:
                chosen = (majority.tolist(), agreement, excess, arr)
                break
            if fallback is None:
                fallback = (majority.tolist(), agreement, excess, arr)
        result = chosen or fallback
        if result is None:
            continue
        message, agreement, excess, arr = result

        fidelity = _validate_round_trip(method, len(message), configs, reference_image)
        if fidelity < KNOWN_SCHEME_MIN_ROUND_TRIP_FIDELITY:
            print(
                f"[known-scheme] rejecting {method} {configs} (round-trip fidelity "
                f"{fidelity:.2f} < {KNOWN_SCHEME_MIN_ROUND_TRIP_FIDELITY}); likely a "
                "statistical false positive, not a real match."
            )
            continue
        per_candidate_best[(method, key_cfg)] = (message, configs, agreement, excess)
    if not per_candidate_best:
        return None
    (method, _key_cfg), (message, configs, agreement, _excess) = max(
        per_candidate_best.items(), key=lambda kv: kv[1][3]
    )
    return method, message, configs, agreement


def forge_via_known_scheme(target: np.ndarray, method: str, message: list[int], configs: dict) -> np.ndarray:
   
    import cv2
    from imwatermark import WatermarkEncoder

    h, w, _ = target.shape
    bgr = cv2.cvtColor(np.clip(target * 255.0, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    work = bgr if (h, w) == (256, 256) else cv2.resize(bgr, (256, 256))
    encoder = WatermarkEncoder()
    encoder.set_watermark("bits", message)
    watermarked = encoder.encode(work, method, **configs)
    if (h, w) != (256, 256):
        watermarked = cv2.resize(watermarked, (w, h))
    return (cv2.cvtColor(watermarked, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)

TRUSTMARK_SECRET_LEN = 100
TRUSTMARK_MATCH_EXCESS = KNOWN_SCHEME_MATCH_EXCESS
TRUSTMARK_MIN_ROUND_TRIP_FIDELITY = KNOWN_SCHEME_MIN_ROUND_TRIP_FIDELITY
TRUSTMARK_MODEL_TYPES = ["C", "Q", "B", "P"]


def _build_trustmark_model(model_type: str):
    from trustmark import TrustMark
    return TrustMark(verbose=False, model_type=model_type, secret_len=TRUSTMARK_SECRET_LEN, use_ECC=False)


def trustmark_available() -> dict | None:
    try:
        models = {mt: _build_trustmark_model(mt) for mt in TRUSTMARK_MODEL_TYPES}
        print(f"[trustmark] models loaded ({', '.join(TRUSTMARK_MODEL_TYPES)}, 100-bit each).")
        return models
    except Exception as exc:
        print(f"[trustmark] unavailable ({exc}); skipping TrustMark identification.")
        return None


def _trustmark_decode_one(model, img: Image.Image) -> np.ndarray:
    import torch
    from torchvision import transforms

    stego_image = img.resize((model.model_resolution_dec, model.model_resolution_dec), Image.BILINEAR)
    stego = transforms.ToTensor()(stego_image).unsqueeze(0).to(model.decoder.device) * 2.0 - 1.0
    with torch.no_grad():
        bits = (model.decoder.decoder(stego) > 0).cpu().numpy()[0].astype(int)
    return bits


def _trustmark_decode_bits(model, paths: list[Path]) -> np.ndarray:
    return np.array([_trustmark_decode_one(model, Image.open(p).convert("RGB")) for p in paths])


def trustmark_baseline(model, clean_sample_paths: list[Path]) -> float:
    arr = _trustmark_decode_bits(model, clean_sample_paths)
    majority = (arr.mean(axis=0) > 0.5).astype(int)
    return float((arr == majority).mean())


def _trustmark_validate_round_trip(model, reference_path: Path, trials: int = 10) -> float:
    rng = np.random.default_rng(0)
    ref_img = Image.open(reference_path).convert("RGB")
    fidelities = []
    for _ in range(trials):
        test_msg = rng.integers(0, 2, size=TRUSTMARK_SECRET_LEN)
        secret_str = "".join(map(str, test_msg.tolist()))
        stego = model.encode(ref_img, secret_str, MODE="binary")
        recovered = _trustmark_decode_one(model, stego)
        fidelities.append(float(np.mean(recovered == test_msg)))
    return float(np.mean(fidelities))


def trustmark_baselines(models: dict, clean_sample_paths: list[Path]) -> dict[str, float]:
    return {mt: trustmark_baseline(model, clean_sample_paths) for mt, model in models.items()}


def detect_trustmark(
    models: dict, baselines: dict[str, float], source_paths: list[Path], reference_path: Path
) -> tuple[str, list[int], float] | None:
    best = None
    for mt, model in models.items():
        baseline = baselines[mt]
        arr = _trustmark_decode_bits(model, source_paths)
        majority = (arr.mean(axis=0) > 0.5).astype(int)
        agreement = float((arr == majority).mean())
        excess = agreement - baseline
        if excess < TRUSTMARK_MATCH_EXCESS:
            print(f"[trustmark:{mt}] no match (agreement={agreement:.4f} baseline={baseline:.4f} excess={excess:+.4f})")
            continue
        fidelity = _trustmark_validate_round_trip(model, reference_path)
        if fidelity < TRUSTMARK_MIN_ROUND_TRIP_FIDELITY:
            print(f"[trustmark:{mt}] rejecting (round-trip fidelity {fidelity:.2f} < {TRUSTMARK_MIN_ROUND_TRIP_FIDELITY})")
            continue
        print(f"[trustmark:{mt}] MATCH: agreement={agreement:.4f} baseline={baseline:.4f} excess={excess:+.4f} round-trip={fidelity:.2f}")
        if best is None or excess > best[3]:
            best = (mt, majority.tolist(), agreement, excess)
    if best is None:
        return None
    mt, message, agreement, _excess = best
    return mt, message, agreement


def forge_via_trustmark(model, target: np.ndarray, message: list[int]) -> np.ndarray:
    img = Image.fromarray(np.clip(target * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    secret_str = "".join(map(str, message))
    stego = model.encode(img, secret_str, MODE="binary")
    return np.asarray(stego, dtype=np.float32) / 255.0


ROSTEALS_CKPT_URL = "https://kahlan.cvssp.org/data/Flickr25K/tubui/cvpr23_wmf/epoch=000017-step=000449999.ckpt"
ROSTEALS_CKPT_PATH = Path(__file__).resolve().parent / ".cache" / "rosteals" / "rosteals.ckpt"
ROSTEALS_MESSAGE_LENGTH = 100
ROSTEALS_INPUT_SIZE = 256           
ROSTEALS_MATCH_EXCESS = KNOWN_SCHEME_MATCH_EXCESS
ROSTEALS_MIN_ROUND_TRIP_FIDELITY = KNOWN_SCHEME_MIN_ROUND_TRIP_FIDELITY


def _rosteals_ensure_checkpoint() -> Path:
    if not ROSTEALS_CKPT_PATH.is_file():
        import urllib.request

        ROSTEALS_CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
        print(f"[rosteals] downloading pretrained checkpoint (~520MB) to {ROSTEALS_CKPT_PATH} ...")
        urllib.request.urlretrieve(ROSTEALS_CKPT_URL, ROSTEALS_CKPT_PATH)
    return ROSTEALS_CKPT_PATH


def _build_rosteals_models() -> dict:
    import torch
    import torch.nn as nn
    import torchvision
    from diffusers.models import VQModel
    from diffusers.pipelines.stable_diffusion.convert_from_ckpt import convert_ldm_vae_checkpoint

    ckpt_path = _rosteals_ensure_checkpoint()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = ckpt["state_dict"]

    ae_sd = {k[len("ae."):]: v for k, v in state_dict.items() if k.startswith("ae.")}
    vq = VQModel(
        in_channels=3, out_channels=3,
        down_block_types=("DownEncoderBlock2D",) * 3,
        up_block_types=("UpDecoderBlock2D",) * 3,
        block_out_channels=(128, 256, 512), layers_per_block=2,
        latent_channels=3, num_vq_embeddings=8192, vq_embed_dim=3, norm_num_groups=32,
    )
    converted = convert_ldm_vae_checkpoint(ae_sd, dict(vq.config))
    converted["quantize.embedding.weight"] = ae_sd["quantize.embedding.weight"]
    vq.load_state_dict(converted, strict=True)
    vq.eval()
    for p in vq.parameters():
        p.requires_grad_(False)

    class View(nn.Module):
        def __init__(self, *shape):
            super().__init__()
            self.shape = shape

        def forward(self, x):
            return x.view(*self.shape)

    def zero_module(m):
        for p in m.parameters():
            p.detach().zero_()
        return m

    secret_scaler = nn.Sequential(
        nn.Linear(ROSTEALS_MESSAGE_LENGTH, 32 * 32 * 3), nn.SiLU(), View(-1, 3, 32, 32),
        nn.Upsample(scale_factor=(2, 2)), zero_module(nn.Conv2d(3, 3, 3, padding=1)),
    )
    scaler_sd = {k[len("control.secret_scaler."):]: v for k, v in state_dict.items() if k.startswith("control.secret_scaler.")}
    secret_scaler.load_state_dict(scaler_sd, strict=True)
    secret_scaler.eval()
    for p in secret_scaler.parameters():
        p.requires_grad_(False)

    decoder = torchvision.models.resnet50(weights=None)
    decoder.fc = nn.Linear(decoder.fc.in_features, ROSTEALS_MESSAGE_LENGTH)
    decoder_sd = {k[len("decoder.decoder."):]: v for k, v in state_dict.items() if k.startswith("decoder.decoder.")}
    decoder.load_state_dict(decoder_sd, strict=True)
    decoder.eval()
    for p in decoder.parameters():
        p.requires_grad_(False)

    return {"vq": vq, "secret_scaler": secret_scaler, "decoder": decoder}


def rosteals_available() -> dict | None:
    try:
        models = _build_rosteals_models()
        print("[rosteals] models loaded (VQGAN autoencoder + secret encoder + resnet50 decoder).")
        return models
    except Exception as exc:
        print(f"[rosteals] unavailable ({exc}); skipping RoSteALS identification.")
        return None


def _rosteals_decode_one(models: dict, arr: np.ndarray) -> np.ndarray:
    """arr: RGB float [0,1] at any resolution. Returns the decoded 100-bit message."""
    import torch

    work = resize_to(arr, ROSTEALS_INPUT_SIZE, ROSTEALS_INPUT_SIZE)
    x = torch.from_numpy((work * 2.0 - 1.0).transpose(2, 0, 1)[None]).float()
    with torch.no_grad():
        out = models["decoder"](x)
    return (out[0] > 0).numpy().astype(int)


def _rosteals_decode_bits(models: dict, paths: list[Path]) -> np.ndarray:
    return np.array([_rosteals_decode_one(models, load_rgb(p)) for p in paths])


def _rosteals_encode(models: dict, target: np.ndarray, message: list[int]) -> np.ndarray:
    import torch

    h, w, _ = target.shape
    work = resize_to(target, ROSTEALS_INPUT_SIZE, ROSTEALS_INPUT_SIZE)
    x = torch.from_numpy((work * 2.0 - 1.0).transpose(2, 0, 1)[None]).float()
    secret = torch.tensor(message, dtype=torch.float32)[None]
    with torch.no_grad():
        z = models["vq"].encode(x).latents
        c = models["secret_scaler"](secret)
        stego = models["vq"].decode(z + c).sample.clamp(-1.0, 1.0)
    stego_arr = (stego[0].permute(1, 2, 0).numpy() + 1.0) / 2.0
    return resize_to(np.clip(stego_arr, 0.0, 1.0).astype(np.float32), h, w)


def _rosteals_validate_round_trip(models: dict, reference_image: np.ndarray, trials: int = 10) -> float:
   
    rng = np.random.default_rng(0)
    fidelities = []
    for _ in range(trials):
        test_msg = rng.integers(0, 2, size=ROSTEALS_MESSAGE_LENGTH).tolist()
        forged = _rosteals_encode(models, reference_image, test_msg)
        recovered = _rosteals_decode_one(models, forged)
        fidelities.append(float(np.mean(np.array(recovered) == np.array(test_msg))))
    return float(np.mean(fidelities))


def rosteals_baseline(models: dict, clean_sample_paths: list[Path]) -> float:
    
    arr = _rosteals_decode_bits(models, clean_sample_paths)
    majority = (arr.mean(axis=0) > 0.5).astype(int)
    return float((arr == majority).mean())


def detect_rosteals(
    models: dict, source_paths: list[Path], baseline: float, reference_image: np.ndarray
) -> tuple[list[int], float] | None:
    
    arr = _rosteals_decode_bits(models, source_paths)
    majority = (arr.mean(axis=0) > 0.5).astype(int)
    agreement = float((arr == majority).mean())
    excess = agreement - baseline
    if excess < ROSTEALS_MATCH_EXCESS:
        print(f"[rosteals] no match (agreement={agreement:.4f} baseline={baseline:.4f} excess={excess:+.4f})")
        return None
    fidelity = _rosteals_validate_round_trip(models, reference_image)
    if fidelity < ROSTEALS_MIN_ROUND_TRIP_FIDELITY:
        print(f"[rosteals] rejecting (round-trip fidelity {fidelity:.2f} < {ROSTEALS_MIN_ROUND_TRIP_FIDELITY})")
        return None
    print(f"[rosteals] MATCH: agreement={agreement:.4f} baseline={baseline:.4f} excess={excess:+.4f} round-trip={fidelity:.2f}")
    return majority.tolist(), agreement


#package into zip
def create_flat_zip(image_paths: list[Path], zip_path: Path) -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(image_paths, key=natural_key):
            zf.write(path, arcname=path.name)


def validate_submission_dir(folder: Path) -> list[Path]:
    pngs = numbered_pngs(folder, 1, NUM_TARGETS)
    expected = {f"{i}.png" for i in range(1, NUM_TARGETS + 1)}
    found = {p.name for p in pngs}
    missing = sorted(expected - found, key=lambda n: int(n.split(".")[0]))
    extra = sorted(found - expected)
    if missing or extra or len(pngs) != NUM_TARGETS:
        raise ValueError(f"Malformed submission folder. count={len(pngs)} missing={missing[:5]} extra={extra[:5]}")
    return pngs



def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="Dataset", help="Dataset root containing clean_targets/ and watermarked_sources/.")
    parser.add_argument("--out-dir", default="outputs/forged", help="Directory for forged PNGs.")
    parser.add_argument("--zip", default="outputs/forged.zip", help="Output submission zip path.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dataset_root = Path(args.dataset)
    clean_dir = dataset_root / "clean_targets"
    src_root = dataset_root / "watermarked_sources"
    out_dir = Path(args.out_dir)

    if not clean_dir.is_dir():
        raise FileNotFoundError(f"Missing clean target folder: {clean_dir}")
    if not src_root.is_dir():
        raise FileNotFoundError(f"Missing watermarked source folder: {src_root}")
    clean_count = len(numbered_pngs(clean_dir, 1, NUM_TARGETS))
    if clean_count != NUM_TARGETS:
        raise ValueError(f"Expected {NUM_TARGETS} target PNGs named 1.png..{NUM_TARGETS}.png, found {clean_count}")

    # Load all sources per WM_i once, at each group's own canonical resolution.
    wm_sources: dict[int, list[np.ndarray]] = {}
    wm_shapes: dict[int, tuple[int, int]] = {}
    wm_source_paths: dict[int, list[Path]] = {}
    for wm_id in range(1, NUM_WM + 1):
        paths = find_source_pngs(src_root, wm_id)
        wm_source_paths[wm_id] = paths
        imgs = [load_rgb(p) for p in paths]
        shape = choose_common_shape(imgs)
        wm_sources[wm_id] = [resize_to(im, shape[0], shape[1]) for im in imgs]
        wm_shapes[wm_id] = shape
        print(f"[WM_{wm_id}] {len(imgs)} sources found at shape {shape}")


    known_scheme_matches: dict[int, tuple[str, list[int], dict]] = {}
    if known_scheme_available():
        clean_sample_paths = numbered_pngs(clean_dir, 1, NUM_TARGETS)[:25]
        baselines = known_scheme_baselines(clean_sample_paths)
        for wm_id in range(1, NUM_WM + 1):
            reference_image = _iw_load_bgr(group_reference_path(clean_dir, wm_id))
            match = detect_known_scheme(wm_source_paths[wm_id], baselines, reference_image)
            if match is not None:
                method, message, configs, agreement = match
                known_scheme_matches[wm_id] = (method, message, configs)
                print(
                    f"[WM_{wm_id}] KNOWN SCHEME MATCH: {method} {configs}, "
                    f"agreement={agreement:.4f}, message={message}"
                )


    trustmark_models = None
    remaining_for_trustmark = [wm_id for wm_id in range(1, NUM_WM + 1) if wm_id not in known_scheme_matches]
    if remaining_for_trustmark:
        trustmark_models = trustmark_available()
    if trustmark_models is not None:
        trustmark_clean_paths = numbered_pngs(clean_dir, 1, NUM_TARGETS)[:25]
        trustmark_baseline_agreements = trustmark_baselines(trustmark_models, trustmark_clean_paths)
        for wm_id in remaining_for_trustmark:
            trustmark_reference_path = group_reference_path(clean_dir, wm_id)
            match = detect_trustmark(trustmark_models, trustmark_baseline_agreements, wm_source_paths[wm_id], trustmark_reference_path)
            if match is not None:
                model_type, message, agreement = match
                known_scheme_matches[wm_id] = ("trustmark", message, {"model_type": model_type})
                print(f"[WM_{wm_id}] KNOWN SCHEME MATCH: trustmark ({model_type}), agreement={agreement:.4f}, message={message}")

    estimate_groups = [wm_id for wm_id in range(1, NUM_WM + 1) if wm_id not in known_scheme_matches]

    
    shapes_needed = {wm_shapes[wm_id] for wm_id in estimate_groups}
    clean_ref_means = compute_clean_reference_means(clean_dir, shapes_needed) if shapes_needed else {}

    templates: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    consistencies: dict[int, tuple[float, float]] = {}
    for wm_id in estimate_groups:
        imgs = wm_sources[wm_id]
        shape = wm_shapes[wm_id]
        mean_watermarked = np.mean(np.stack(imgs, axis=0), axis=0).astype(np.float32)
        delta_yang = yang_extract_pattern(mean_watermarked, clean_ref_means[shape])
        delta_kutter = kutter_copy_attack(imgs)
        templates[wm_id] = (delta_yang, delta_kutter)
        raw, baseline = sign_consistency(imgs)
        consistencies[wm_id] = (raw, baseline)
        print(
            f"[WM_{wm_id}] delta_yang std={delta_yang.std():.5f} "
            f"delta_kutter std={delta_kutter.std():.5f}  "
            f"sign_consistency={raw:.4f} (random baseline={baseline:.4f})"
        )

    strength_multipliers = signal_strength_multipliers(consistencies) if consistencies else {}
    for wm_id in estimate_groups:
        print(f"[WM_{wm_id}] strength_multiplier={strength_multipliers[wm_id]:.3f}")

    
    no_signal_groups = [
        wm_id for wm_id, (raw, baseline) in consistencies.items() if (raw - baseline) < PREF_NO_SIGNAL_EXCESS
    ]
    pref_templates: dict[int, np.ndarray] = {}
    if no_signal_groups:
        print(f"No-signal groups (sign_consistency excess < {PREF_NO_SIGNAL_EXCESS}): {no_signal_groups}")
        print("Running the preference-model estimator [3] for these groups only (this is the slow part).")
        for wm_id in no_signal_groups:
            delta_pref = pref_extract_pattern(wm_sources[wm_id], wm_id)
            if delta_pref is not None:
                pref_templates[wm_id] = delta_pref
                print(f"[WM_{wm_id}] delta_pref std={delta_pref.std():.5f}")

    # Forge all 200 targets according to the fixed assignment mapping.
    out_dir.mkdir(parents=True, exist_ok=True)
    forged_paths: list[Path] = []
    for wm_id in range(1, NUM_WM + 1):
        start, end = assignment_batch_for_wm(wm_id)
        targets = numbered_pngs(clean_dir, start, end)
        if len(targets) != SOURCES_PER_WM:
            raise ValueError(f"Expected {SOURCES_PER_WM} clean targets for WM_{wm_id}, found {len(targets)}")

        known_match = known_scheme_matches.get(wm_id)
        if known_match is not None:
            method, message, configs = known_match
        else:
            delta_yang, delta_kutter = templates[wm_id]
            delta_pref = pref_templates.get(wm_id)
            multiplier = strength_multipliers[wm_id]

        wm_mad, wm_psnr = [], []
        for path in tqdm(targets, desc=f"Forging WM_{wm_id}"):
            img = load_rgb(path)
            if known_match is not None and method == "rosteals":
                forged = _rosteals_encode(rosteals_models, img, message)
            elif known_match is not None and method == "trustmark":
                forged = forge_via_trustmark(trustmark_models[configs["model_type"]], img, message)
            elif known_match is not None:
                forged = forge_via_known_scheme(img, method, message, configs)
            else:
                forged = forge_image(img, delta_yang, delta_kutter, strength_multiplier=multiplier, delta_pref=delta_pref)
            out_path = out_dir / path.name
            save_rgb(forged, out_path)
            forged_paths.append(out_path)

            d = forged - img
            mse = float(np.mean(d ** 2))
            wm_mad.append(float(np.mean(np.abs(d))) * 255.0)
            wm_psnr.append(99.0 if mse < 1e-12 else -10.0 * np.log10(mse))
        tag = f"known-scheme={method}" if known_match is not None else "estimated"
        print(
            f"[WM_{wm_id}] ({tag}) quality: mean_abs_delta={np.mean(wm_mad):.2f}/255  "
            f"PSNR mean={np.mean(wm_psnr):.1f}dB min={np.min(wm_psnr):.1f}dB "
            f"(rough proxy only -- the grader uses LPIPS, Sqlt = exp(-8*LPIPS))"
        )

    final_pngs = validate_submission_dir(out_dir)
    zip_path = Path(args.zip)
    create_flat_zip(final_pngs, zip_path)
    print(f"Created submission zip: {zip_path.resolve()}")
    print(f"YANG_STRENGTH={YANG_STRENGTH}  KUTTER_MAX_DELTA={KUTTER_MAX_DELTA * 255:.1f}/255  KUTTER_ALPHA={KUTTER_ALPHA}")


if __name__ == "__main__":
    main()
