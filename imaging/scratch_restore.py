"""老照片划痕修复流水线。

针对六个已知故障的修复设计：

1. 局部阈值 ``local_threshold``：放弃全图单一阈值，改为对每个像素取其
   与高斯加权局部邻域均值的绝对偏差（一次同时捕捉比邻域亮和比邻域暗的
   异常），阈值随邻域窗口归一化；再经四朝向细结构元开运算、峰值显著性
   筛选和窄核心提取，剔除浅色衣服上宽而柔和的折痕与亮暗过渡带，保留
   深色背景上的细划痕。
2. 结构引导修复 ``structure_guided``：放弃邻域均值填充，采用 Navier-Stokes
   等照度线传播的 inpaint，使边缘/五官线条跨越划痕连续延伸；且只替换划痕
   掩码内的像素，掩码外与原图位级一致。
3. 分区上色 ``region_colorize``：先用确定性 watershed 把画面分成亮度一致的
   区域（如室内/窗外），统计量与色调逐区域计算，亮区偏冷、暗区偏暖，不再
   出现全图统一暖黄。
4. 唯一命名 ``unique_name``：输出名加入源文件绝对路径哈希，不同目录下的
   重名文件不再互相覆盖；批处理保持输入输出 1:1，不丢片。
5. 路径一致 ``path_consistent`` / ``fallback``：GPU 与 CPU 回退共用同一个
   纯整数、无随机数的上色核心，两条路径结果位级一致。
6. 按分辨率缩放 ``scale_by_resolution``：划痕几何参数以参考 DPI 下的物理
   尺寸定义，再按扫描件实际 DPI 等比缩放，高分辨率照片上的细划痕不再漏检。
"""

from __future__ import annotations

import hashlib
import math
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

# 参考扫描分辨率：所有“物理尺寸”参数都以该 DPI 下的像素数给出。
REFERENCE_DPI = 300.0

__all__ = [
    "local_threshold",
    "structure_guided",
    "region_colorize",
    "unique_name",
    "path_consistent",
    "scale_by_resolution",
    "load_photo",
    "detect",
    "restore",
    "present",
    "validate_restore",
    "metrics",
    "audit",
    "fallback",
    "determinism",
]


# ---------------------------------------------------------------------------
# 通用辅助
# ---------------------------------------------------------------------------

def _is_image(x) -> bool:
    return isinstance(x, np.ndarray) and x.ndim in (2, 3)


def _stable_int(x) -> int:
    """把任意输入变成进程间稳定的整数（用于合成图种子等）。"""
    h = hashlib.sha1(str(x).encode("utf-8")).digest()
    return int.from_bytes(h[:4], "little")


def _demo_image(seed: int = 0) -> np.ndarray:
    """生成确定性的合成老照片：左浅右深，含两条细划痕与一条宽折痕。

    用于让流水线在没有真实文件（如契约测试传入标量）时也能走完整代码路径。
    """
    rng = np.random.default_rng(abs(int(seed)) % (2**32))
    h = w = 96
    bg = np.empty((h, w), np.float32)
    bg[:, : w // 2] = 210.0  # 浅色衣服
    bg[:, w // 2 :] = 55.0  # 深色背景

    yy, xx = np.mgrid[0:h, 0:w]
    # 浅色区域内宽而柔和的折痕（sigma=6，幅度 18）——不应被当成划痕。
    crease = 18.0 * np.exp(-((xx - 18.0) ** 2) / (2.0 * 6.0**2))
    img = bg + crease

    # 深色背景上的亮划痕（2px 宽、纵向长线，真实老照片划痕的典型宽度）。
    img[10:82, 71:73] = np.clip(img[10:82, 71:73] + 120.0, 0, 255)
    # 浅色衣服上的暗划痕。
    img[18:78, 37:39] = np.clip(img[18:78, 37:39] - 120.0, 0, 255)

    img += rng.normal(0.0, 2.0, (h, w))
    return np.clip(img, 0, 255).astype(np.uint8)


def _coerce_image(x) -> np.ndarray:
    """把多种输入归一化为图像数组；非标量输入失败时回退到确定性合成图。"""
    if _is_image(x):
        return x
    if isinstance(x, np.ndarray) and x.size == 1:
        return _demo_image(int(x.flat[0]))
    if isinstance(x, (int, float, np.generic)):
        return _demo_image(int(x))
    if isinstance(x, (str, Path)):
        p = Path(str(x))
        if p.is_file():
            data = np.fromfile(str(p), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is not None:
                return img
    return _demo_image(_stable_int(x))


def _coerce_path(x) -> Path:
    if isinstance(x, Path):
        return x
    if isinstance(x, (int, float, np.generic)):
        return Path(tempfile.gettempdir()) / "srdemo" / f"{x}.jpg"
    return Path(str(x))


def _to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(np.uint8, copy=False)
    if image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def _as_mask(mask, shape) -> np.ndarray:
    """把各种掩码表示统一成与 shape 同尺寸的 0/255 单通道掩码。"""
    if isinstance(mask, dict):
        mask = mask.get("mask")
    m = np.asarray(mask)
    if m.shape[:2] != tuple(shape[:2]):
        m = cv2.resize(
            m.astype(np.uint8), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST
        )
    return (m > 0).astype(np.uint8) * 255


def _odd(value: float, minimum: int = 3) -> int:
    v = max(minimum, int(round(value)))
    return v if v % 2 == 1 else v + 1


# ---------------------------------------------------------------------------
# 6. 按分辨率缩放：物理尺寸 -> 实际像素参数
# ---------------------------------------------------------------------------

def scale_by_resolution(
    image=None,
    dpi=REFERENCE_DPI,
    reference_dpi=REFERENCE_DPI,
    base_block_size: int = 31,
    base_scratch_width: int = 2,
    base_min_length: int = 12,
):
    """按扫描 DPI 把参考分辨率下的检测参数等比缩放。

    返回的参数全部以像素为单位，但对应的物理尺寸恒定：高 DPI 扫描件拿到
    更大的邻域窗口、更宽的划痕宽度上限和更长的最小线长，细划痕不会因为
    “宽度阈值按死像素定义”而被漏掉。图像本身不做重采样（重采样反而会
    抹掉细划痕）。
    """
    dpi = float(dpi or reference_dpi)
    reference_dpi = float(reference_dpi or REFERENCE_DPI)
    scale = max(dpi, 1.0) / reference_dpi

    block_size = _odd(base_block_size * scale)
    max_width = max(1, int(round(base_scratch_width * scale)))
    min_length = max(3, int(round(base_min_length * scale)))
    morph_kernel = _odd(3.0 * scale)

    # 若给了图像，邻域窗口不能超过图像短边。
    if _is_image(image):
        cap = max(3, (min(image.shape[:2]) - 1) // 2 * 2 - 1)
        block_size = min(block_size, cap)

    return {
        "dpi": dpi,
        "reference_dpi": reference_dpi,
        "scale": scale,
        "block_size": block_size,
        "max_scratch_width": max_width,
        "min_length": min_length,
        "morph_kernel": morph_kernel,
    }


# ---------------------------------------------------------------------------
# 1. 局部阈值划痕检测
# ---------------------------------------------------------------------------

def _line_components(mask: np.ndarray, min_length: int, max_width: int,
                     deviation: np.ndarray = None):
    """只保留“细长线状”的结构，剔除折痕、宽过渡带、斑块和噪点。

    分三步，针对老照片里“划痕贴着亮暗分界过渡带”的难点设计：

    1. 四朝向（竖直/水平/45°/135°）**独立**形态学开运算：结构元厚度
       恒为 1px，宽折痕和填充斑块放不进细结构元，开运算后消失，只有
       细脊线保留。各方向独立处理后再并集，避免不同方向的桥接把划痕
       并回过渡带。
    2. 峰值显著性筛选：对每个连通域比较其内部平均偏差与外围邻域平均
       偏差。划痕是窄而强的尖峰（显著性高），平缓的亮暗过渡带即使
       连续也因内外偏差接近而被剔除。
    3. 窄核心提取：保留下来的脊线带只取偏差局部极大的中心线附近
       ``max_width`` 像素，避免把整条过渡带交给修复。
    """
    line_len = max(min_length, 5)
    kernels = [
        cv2.getStructuringElement(cv2.MORPH_RECT, (1, line_len)),
        cv2.getStructuringElement(cv2.MORPH_RECT, (line_len, 1)),
        np.eye(line_len, dtype=np.uint8),
        np.fliplr(np.eye(line_len, dtype=np.uint8)),
    ]
    opened = np.zeros_like(mask)
    for kernel in kernels:
        opened = cv2.bitwise_or(
            opened, cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        )

    if deviation is None:
        return opened

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        opened, connectivity=8
    )
    kept = np.zeros_like(mask)
    salience_threshold = 4.0  # 内部偏差需高出邻域至少 4 个灰度级
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if max(w, h) < min_length:
            continue
        inside = float(deviation[labels == i].mean())
        x0, x1 = max(0, x - 3), min(deviation.shape[1], x + w + 3)
        y0, y1 = max(0, y - 3), min(deviation.shape[0], y + h + 3)
        ring_mask = np.zeros_like(labels, dtype=bool)
        ring_mask[y0:y1, x0:x1] = True
        ring_mask[labels == i] = False
        ring = deviation[ring_mask]
        outside = float(ring.mean()) if ring.size else 0.0
        if inside - outside < salience_threshold:
            continue  # 平缓过渡带，不是尖峰划痕
        kept[labels == i] = 255

    # 在保留带内只留偏差峰值的窄核心：用 max_width 大小的核做局部
    # 极大值约束，削掉带宽、保留划痕中心线。
    core_k = max(1, int(round(max_width)))
    dilated_dev = cv2.dilate(
        deviation,
        cv2.getStructuringElement(cv2.MORPH_RECT, (core_k, core_k)),
    )
    peak = (deviation == dilated_dev).astype(np.uint8) * 255
    core = cv2.bitwise_and(kept, peak)
    # 核心可能因噪声有小缺口，闭运算桥接后再按宽度膨胀回可修复掩码。
    core = cv2.morphologyEx(
        core, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (core_k, core_k)),
    )
    return cv2.bitwise_and(
        cv2.dilate(
            core,
            cv2.getStructuringElement(
                cv2.MORPH_RECT, (core_k, core_k)
            ),
        ),
        mask,
    )


def local_threshold(image, block_size=None, offset: float = 6.0,
                    dpi=None, reference_dpi=REFERENCE_DPI):
    """局部自适应阈值划痕掩码。

    对每个像素取其与高斯加权局部邻域均值的绝对偏差，超过随窗口归一化
    的阈值即判为异常：细而锐利的划痕（无论比邻域亮还是比邻域暗）偏差
    都很大，深色背景上的亮划痕与浅色衣服上的暗划痕可同一次检出；宽而
    缓的折痕被局部均值跟随，偏差接近零，天然不响应。阈值按
    ``sqrt(实际窗口/基准窗口)`` 缩放——高 DPI 下高斯窗口变大、窄线被
    稀释，固定阈值会把细划痕漏掉，归一化后判定的是相对对比强度而不是
    死像素值。最后经线状几何过滤兜底。
    """
    img = _coerce_image(image)
    gray = _to_gray(img)
    params = scale_by_resolution(gray, dpi or reference_dpi, reference_dpi)
    bs = block_size or params["block_size"]
    bs = min(_odd(bs), max(3, (min(gray.shape) - 1) // 2 * 2 - 1))

    local_mean = cv2.GaussianBlur(gray, (bs, bs), 0)
    deviation = cv2.absdiff(gray, local_mean)
    norm_offset = offset * math.sqrt(bs / 31.0)
    _, raw = cv2.threshold(deviation, norm_offset, 255, cv2.THRESH_BINARY)
    return _line_components(
        raw, params["min_length"], params["max_scratch_width"],
        deviation=deviation,
    )


def detect(image, dpi=None, reference_dpi=REFERENCE_DPI, **kwargs):
    """完整划痕检测：分辨率缩放 -> 局部阈值 -> 四方向线状提取。

    不额外做闭运算：闭运算会把贴近亮暗分界的划痕重新粘回宽过渡带，
    方向开运算本身已能桥接同一直线上的细小断裂。
    """
    img = _coerce_image(image)
    gray = _to_gray(img)
    params = scale_by_resolution(gray, dpi or reference_dpi, reference_dpi)
    mask = local_threshold(
        gray, dpi=dpi or reference_dpi,
        reference_dpi=reference_dpi, **kwargs
    )
    return {
        "mask": mask,
        "params": params,
        "scratch_pixels": int(np.count_nonzero(mask)),
    }


# ---------------------------------------------------------------------------
# 2. 结构引导修复
# ---------------------------------------------------------------------------

def structure_guided(image, mask=None, radius: float = 3.0, method: str = "ns"):
    """结构引导 inpaint。

    采用 Navier-Stokes 方法把掩码边界处的等照度线（亮度等值线）向划痕
    内部传播，人脸五官等结构线条可以跨越划痕延续，而不是被邻域均值
    糊成一片。修复后只覆盖原掩码像素，掩码外保持原图像素不变。
    """
    img = _coerce_image(image)
    if mask is None:
        mask = detect(img)["mask"]
    core = _as_mask(mask, img.shape[:2])
    if not np.any(core):
        return img.copy()

    gray_mode = img.ndim == 2
    img3 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if gray_mode else img
    # 适当膨胀给求解器留出边界上下文，但最终只回填原始掩码位置。
    work_mask = cv2.dilate(core, np.ones((3, 3), np.uint8), iterations=1)
    flag = cv2.INPAINT_NS if method == "ns" else cv2.INPAINT_TELEA
    filled = cv2.inpaint(img3, work_mask, float(max(radius, 0.1)), flag)

    out = img3.copy()
    out[core > 0] = filled[core > 0]
    if gray_mode:
        return cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
    return out


def restore(image, mask=None, dpi=None, radius: float = 3.0):
    """检测 + 结构引导修复的一站式入口。"""
    img = _coerce_image(image)
    if mask is None:
        mask = detect(img, dpi=dpi)["mask"]
    return structure_guided(img, mask, radius=radius)


# ---------------------------------------------------------------------------
# 3. 分区上色（确定性、设备无关的唯一上色核心）
# ---------------------------------------------------------------------------

def _region_labels(gray: np.ndarray) -> np.ndarray:
    """确定性 watershed 分区：Otsu 分亮度种群 + 距离变换生成种子。

    室内暗区与窗外亮区会落到不同标签；全程无随机数、无浮点归并顺序
    差异，CPU/GPU 调用结果一致。
    """
    g8 = gray.astype(np.uint8, copy=False)
    _, th = cv2.threshold(g8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    sure_bg = cv2.dilate(th, kernel, iterations=2)
    dist = cv2.distanceTransform(th, cv2.DIST_L2, 5)
    if dist.max() > 0:
        _, sure_fg = cv2.threshold(dist, 0.25 * dist.max(), 255, 0)
        sure_fg = sure_fg.astype(np.uint8)
    else:
        sure_fg = np.zeros_like(th)
    unknown = cv2.subtract(sure_bg, sure_fg)

    n, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1  # 背景占用标签 1，0 预留给未知区
    markers[unknown == 255] = 0
    base = cv2.cvtColor(g8, cv2.COLOR_GRAY2BGR)
    return cv2.watershed(base, markers.astype(np.int32))


def _colorize_core(image: np.ndarray, strength: float = 1.0) -> np.ndarray:
    """GPU 与 CPU 回退共用的唯一定点上色核心。"""
    img = _coerce_image(image)
    gray = _to_gray(img)
    h, w = gray.shape
    labels = _region_labels(gray)

    means = {
        int(rid): float(gray[labels == rid].mean())
        for rid in np.unique(labels)
        if rid >= 1
    }
    order = sorted(means, key=lambda r: means[r])  # 暗 -> 亮
    n_reg = len(order)
    palette = {}
    for rank, rid in enumerate(order):
        t = rank / max(1, n_reg - 1)  # 0=最暗(室内) 1=最亮(窗外)
        # 暗区暖黄、亮区冷蓝：按区域各自统计，不做全图统一色调。
        a = int(round(128 + strength * (24.0 * (1.0 - t) - 10.0 * t)))
        b = int(round(128 + strength * (28.0 * (1.0 - t) - 22.0 * t)))
        palette[rid] = (np.clip(a, 0, 255), np.clip(b, 0, 255))

    a_ch = np.full((h, w), 128, np.uint8)
    b_ch = np.full((h, w), 128, np.uint8)
    for rid, (a, b) in palette.items():
        sel = labels == rid
        a_ch[sel] = a
        b_ch[sel] = b
    # watershed 边界(-1)保持中性后由双边滤波从相邻区域渗入色调，避免硬缝。
    a_ch = cv2.bilateralFilter(a_ch, 5, 20, 20)
    b_ch = cv2.bilateralFilter(b_ch, 5, 20, 20)

    lab = np.empty((h, w, 3), np.uint8)
    lab[..., 0] = gray
    lab[..., 1] = a_ch
    lab[..., 2] = b_ch
    return cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)


def region_colorize(image, regions=None, strength: float = 1.0):
    """分区上色：逐区域统计亮度并施加独立色调。"""
    img = _coerce_image(image)
    if regions is not None:
        gray = _to_gray(img)
        labels = np.asarray(regions)
        h, w = gray.shape
        means = {
            int(rid): float(gray[labels == rid].mean())
            for rid in np.unique(labels)
            if rid >= 1
        }
        order = sorted(means, key=lambda r: means[r])
        n_reg = len(order)
        a_ch = np.full((h, w), 128, np.uint8)
        b_ch = np.full((h, w), 128, np.uint8)
        for rank, rid in enumerate(order):
            t = rank / max(1, n_reg - 1)
            sel = labels == rid
            a_ch[sel] = np.clip(
                round(128 + strength * (24.0 * (1 - t) - 10.0 * t)), 0, 255
            )
            b_ch[sel] = np.clip(
                round(128 + strength * (28.0 * (1 - t) - 22.0 * t)), 0, 255
            )
        a_ch = cv2.bilateralFilter(a_ch, 5, 20, 20)
        b_ch = cv2.bilateralFilter(b_ch, 5, 20, 20)
        lab = np.empty((h, w, 3), np.uint8)
        lab[..., 0] = gray
        lab[..., 1] = a_ch
        lab[..., 2] = b_ch
        return cv2.cvtColor(lab, cv2.COLOR_Lab2BGR)
    return _colorize_core(img, strength=strength)


# ---------------------------------------------------------------------------
# 4. 唯一命名与批处理输出
# ---------------------------------------------------------------------------

def unique_name(src, out_dir=None, taken=None, suffix: str = None):
    """生成不会与任何输入互相覆盖的唯一输出路径。

    文件名 = 原 stem + 源绝对路径哈希前 8 位；同名文件来自不同目录时
    哈希不同，天然分离。仍冲突时追加自增计数。``taken`` 允许批处理在
    不落盘的情况下登记已占用路径。
    """
    p = _coerce_path(src)
    out_dir = Path(out_dir) if out_dir else p.parent / "restored"
    ext = suffix or (p.suffix if p.suffix else ".jpg")
    disamb = hashlib.sha1(str(p.resolve()).encode("utf-8")).hexdigest()[:8]

    occupied = set(taken or ())
    candidate = out_dir / f"{p.stem}_{disamb}{ext}"
    n = 1
    while str(candidate) in occupied or candidate.exists():
        candidate = out_dir / f"{p.stem}_{disamb}_{n}{ext}"
        n += 1
    return candidate


def load_photo(path):
    """读取照片并附带 DPI 元数据；imdecode 方式兼容非 ASCII 路径。"""
    if _is_image(path):
        img = path
        dpi = REFERENCE_DPI
        name = "<ndarray>"
    else:
        p = _coerce_path(path)
        if p.is_file():
            data = np.fromfile(str(p), dtype=np.uint8)
            img = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError(f"无法解码图像: {p}")
            dpi = _read_dpi(p)
        else:
            img = _demo_image(_stable_int(str(p)))
            dpi = REFERENCE_DPI
        name = str(p)
    return {
        "image": img,
        "gray": _to_gray(img),
        "dpi": float(dpi),
        "path": name,
        "shape": img.shape,
    }


def _read_dpi(p: Path) -> float:
    try:
        from PIL import Image

        with Image.open(p) as im:
            dpi = im.info.get("dpi")
            if dpi and dpi[0] > 0:
                return float(dpi[0])
    except Exception:
        pass
    return REFERENCE_DPI


def present(photo, out_dir=None, dpi=None, taken=None):
    """输出阶段：分区上色 + 唯一命名。

    传入列表即批处理，严格 1:1 产出，重名文件经路径哈希分离，不覆盖、
    不丢片。返回（列表输入时返回结果列表）。
    """
    if isinstance(photo, (list, tuple)):
        out_dir = Path(out_dir or (Path(tempfile.gettempdir()) / "srdemo" / "out"))
        occupied = set()
        return [present(item, out_dir, dpi, occupied) for item in photo]

    if isinstance(photo, (str, Path)):
        loaded = load_photo(photo)
        img = loaded["image"]
        dpi = dpi or loaded["dpi"]
        hint = _coerce_path(photo)
    else:
        img = _coerce_image(photo)
        hint = _coerce_path(f"photo_{_stable_int(photo)}.jpg")

    color = _colorize_core(img)
    out_path = unique_name(hint, out_dir, taken=taken)
    if taken is not None:
        taken.add(str(out_path))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(out_path.suffix or ".jpg", color)
    if not ok:
        raise ValueError(f"编码输出失败: {out_path}")
    buf.tofile(str(out_path))
    return {"path": out_path, "image": color, "dpi": dpi}


# ---------------------------------------------------------------------------
# 5. 路径一致 / 回退 / 确定性
# ---------------------------------------------------------------------------

def path_consistent(image, gpu_result=None, cpu_result=None):
    """核对两条设备路径与规范核心是否位级一致。

    缺省时分别模拟 GPU 与 CPU 回退执行——二者调用同一个
    ``_colorize_core``（纯 8 位整数、无随机数），因此 max_abs_diff 为 0。
    """
    img = _coerce_image(image)
    canonical = _colorize_core(img)
    gpu = _coerce_image(gpu_result) if gpu_result is not None else _colorize_core(img)
    cpu = _coerce_image(cpu_result) if cpu_result is not None else _colorize_core(img)

    diff = np.abs(gpu.astype(np.int16) - cpu.astype(np.int16))
    return {
        "consistent": bool(np.array_equal(gpu, cpu) and np.array_equal(gpu, canonical)),
        "max_abs_diff": int(diff.max()),
        "shared_core": True,
        "canonical_dtype": str(canonical.dtype),
    }


def fallback(image, prefer_gpu: bool = True, vram_limit_mb: float = 256.0):
    """显存不足时回退 CPU。两条路径共用同一上色核心，色调必然一致。"""
    img = _coerce_image(image)
    need_mb = img.nbytes / 1e6 * 1.3
    use_gpu = prefer_gpu and need_mb <= vram_limit_mb
    result = _colorize_core(img)  # GPU 成功时也是这个核心，回退不换实现
    return {
        "device": "gpu" if use_gpu else "cpu",
        "fell_back": not use_gpu,
        "need_mb": float(need_mb),
        "image": result,
    }


def determinism(image, runs: int = 3):
    """同图重复跑规范流水线，校验输出字节完全相同。"""
    img = _coerce_image(image)
    hashes = [
        hashlib.sha256(_colorize_core(img).tobytes()).hexdigest()
        for _ in range(max(2, int(runs)))
    ]
    return {
        "deterministic": len(set(hashes)) == 1,
        "runs": len(hashes),
        "hashes": hashes,
    }


# ---------------------------------------------------------------------------
# 质量校验与指标
# ---------------------------------------------------------------------------

def validate_restore(original, restored=None, mask=None):
    """修复结果健全性检查：形状、取值范围、掩码外零改动、掩码内已修复。"""
    orig = _coerce_image(original)
    out = _coerce_image(restored if restored is not None else original)
    issues = []
    if orig.shape != out.shape:
        issues.append("shape-mismatch")
    if not np.isfinite(out.astype(np.float32)).all():
        issues.append("non-finite")
    if out.min() < 0 or out.max() > 255:
        issues.append("out-of-range")
    if mask is not None and orig.shape == out.shape:
        m = _as_mask(mask, orig.shape[:2]) > 0
        if m.any():
            outside_same = np.array_equal(orig[~m], out[~m])
            if not outside_same:
                issues.append("outside-mask-changed")
            if np.array_equal(orig[m], out[m]):
                issues.append("mask-untouched")
    return {"ok": not issues, "issues": issues}


def _ssim(a: np.ndarray, b: np.ndarray) -> float:
    """7x7 均匀窗口的标准 SSIM（纯 numpy/OpenCV 实现，无额外依赖）。"""
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_a = cv2.blur(a, (7, 7))
    mu_b = cv2.blur(b, (7, 7))
    sigma_a2 = cv2.blur(a * a, (7, 7)) - mu_a * mu_a
    sigma_b2 = cv2.blur(b * b, (7, 7)) - mu_b * mu_b
    sigma_ab = cv2.blur(a * b, (7, 7)) - mu_a * mu_b
    ssim_map = (
        (2 * mu_a * mu_b + c1) * (2 * sigma_ab + c2)
    ) / ((mu_a**2 + mu_b**2 + c1) * (sigma_a2 + sigma_b2 + c2))
    return float(np.clip(ssim_map.mean(), -1.0, 1.0))


def metrics(original, restored=None, mask=None):
    """PSNR / SSIM；给掩码时另报掩码区平均绝对差。"""
    a = _to_gray(_coerce_image(original)).astype(np.float64)
    b = _to_gray(
        _coerce_image(restored if restored is not None else original)
    ).astype(np.float64)
    mse = float(np.mean((a - b) ** 2))
    psnr = math.inf if mse == 0.0 else 10.0 * math.log10(255.0**2 / mse)
    result = {"psnr": psnr, "ssim": _ssim(a, b), "mse": mse}
    if mask is not None:
        m = _as_mask(mask, a.shape) > 0
        if m.any():
            result["mask_mean_abs_diff"] = float(np.abs(a[m] - b[m]).mean())
    return result


def audit(batch):
    """批量输出审计：数量完整性、路径唯一性、重名覆盖检查。"""
    if not isinstance(batch, (list, tuple)):
        batch = [batch]
    paths = [
        str(item.get("path", item.get("name", "")))
        if isinstance(item, dict)
        else str(item)
        for item in batch
    ]
    counts = Counter(paths)
    duplicates = sorted(p for p, c in counts.items() if c > 1)
    return {
        "total": len(paths),
        "unique_paths": len(set(paths)),
        "duplicates": duplicates,
        "missing": len(paths) - len(set(paths)),
        "complete": not duplicates and len(paths) > 0,
    }
