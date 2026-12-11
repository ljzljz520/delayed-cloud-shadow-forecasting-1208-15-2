"""相机底图的确定性渲染。

同一个 (屋顶, 时次, 版次) 必须始终渲染出逐像素一致的底图，抽验条目靠内容摘要
把它钉死；打乱批次、迟回版次都不能让签注指到别的画面上。
"""

import hashlib

import numpy as np


def frame_id(station, slot, edition=0):
    return f"CAM-{station:02d}-{int(slot):05d}-v{int(edition)}"


def render_frame(station, slot, edition=0, size=128):
    """渲染一帧屋顶相机画面（uint8 RGB）。

    station/slot 决定云影位置，edition=0 是抽验取样的原始底图，晚回的
    重发版（edition>=1）允许画面细节不同。
    """
    size = int(size)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / max(size - 1, 1)
    v = yy / max(size - 1, 1)

    # 天空到屋顶的分带：上半天空、下半屋面
    sky = np.array([92.0, 128.0, 190.0], dtype=np.float32)
    roof = np.array([70.0, 66.0, 60.0], dtype=np.float32)
    horizon = 0.55 + 0.04 * np.sin(0.7 * station + 0.15 * slot)
    band = np.clip((v - horizon) / 0.06, 0.0, 1.0)[..., None]
    img = sky * (1.0 - band) + roof * band

    # 屋面纹理（板缝），与站号/时次无关的固定图案
    seams = 0.5 + 0.5 * np.sin(2.0 * np.pi * xx / (size / 9.0))
    img += (seams[..., None] * 10.0) * band

    # 云影：一片云随 slot 从左上向右下掠过
    phase = 0.35 * slot + 1.7 * station
    cloud = np.sin(0.11 * xx + phase) * np.cos(0.09 * yy - 0.4 * phase)
    cloud = 1.0 / (1.0 + np.exp(-3.6 * cloud))
    shadow = 0.62 * cloud

    # 版次差异：重发照片的传感器增益/压缩抖动，不影响原始底图
    gain = 1.0 + 0.06 * np.sin(0.9 * edition + 0.3 * station)
    jitter = 4.0 * np.sin(0.53 * xx + 1.1 * edition) * np.cos(0.47 * yy - 0.7 * edition)
    img = img * gain - shadow[..., None] * 46.0 + jitter[..., None] * band

    return np.ascontiguousarray(np.clip(img, 0.0, 255.0).astype(np.uint8))


def frame_digest(img):
    return hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest()
