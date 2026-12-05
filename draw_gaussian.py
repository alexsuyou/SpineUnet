import numpy as np
import cv2
import matplotlib.pyplot as plt
import math


def gaussian_radius(det_size, min_overlap=0.7):
    height, width = det_size

    a1  = 1
    b1  = (height + width)
    c1  = width * height * (1 - min_overlap) / (1 + min_overlap)
    sq1 = np.sqrt(b1 ** 2 - 4 * a1 * c1)
    r1  = (b1 + sq1) / 2

    a2  = 4
    b2  = 2 * (height + width)
    c2  = (1 - min_overlap) * width * height
    sq2 = np.sqrt(b2 ** 2 - 4 * a2 * c2)
    r2  = (b2 + sq2) / 2

    a3  = 4 * min_overlap
    b3  = -2 * min_overlap * (height + width)
    c3  = (min_overlap - 1) * width * height
    sq3 = np.sqrt(b3 ** 2 - 4 * a3 * c3)
    r3  = (b3 + sq3) / 2
    return min(r1, r2, r3)

def gaussian2D(shape, sigma=1):
    m, n = [(ss - 1.) / 2. for ss in shape]
    y, x = np.ogrid[-m:m+1,-n:n+1]

    h = np.exp(-(x * x + y * y) / (2 * sigma * sigma))
    h[h < np.finfo(h.dtype).eps * h.max()] = 0
    return h

def draw_umich_gaussian(heatmap, center, radius, k=1):
    #radius = int(np.clip(round(radius), 2, 4)) # 更改
    diameter = 2 * radius + 1
    gaussian = gaussian2D((diameter, diameter), sigma=diameter / 6)

    x, y = int(center[0]), int(center[1])

    height, width = heatmap.shape[0:2]

    left, right = min(x, radius), min(width - x, radius + 1)
    top, bottom = min(y, radius), min(height - y, radius + 1)

    masked_heatmap = heatmap[y - top:y + bottom, x - left:x + right]
    masked_gaussian = gaussian[radius - top:radius + bottom, radius - left:radius + right]
    if min(masked_gaussian.shape) > 0 and min(masked_heatmap.shape) > 0:  # TODO debug
        np.maximum(masked_heatmap, masked_gaussian * k, out=masked_heatmap)
    return heatmap

def _heatmap_to_overlay_cv2(img_bgr_resized, hm_2d, alpha=0.55, colormap=cv2.COLORMAP_JET):
    hm_norm = np.clip(hm_2d, 0.0, 1.0)
    hm_u8 = (hm_norm * 255).astype(np.uint8)
    hm_color = cv2.applyColorMap(hm_u8, colormap)
    return cv2.addWeighted(img_bgr_resized, 1.0 - alpha, hm_color, alpha, 0)


def visualize_all_and_64_channels_cv2(
    img_bgr,
    hm_channels,
    max_grid_channels=64,
    cols=8,
    overlay_on_img=False,
):
    """
    - 視窗 1：所有通道疊在一起（取 max）的熱圖
    - 視窗 2：全部 64 個通道（8x8 網格）逐一排列的熱圖
    """
    num_ch, h_hm, w_hm = hm_channels.shape
    img_resized = cv2.resize(img_bgr.astype(np.uint8), (w_hm, h_hm))

    # 1. 所有通道疊在一起的熱圖（取 max）
    all_max = np.max(hm_channels, axis=0)
    vis_all = _heatmap_to_overlay_cv2(img_resized, all_max, alpha=0.55, colormap=cv2.COLORMAP_JET)
    cv2.putText(vis_all, f"All {num_ch} Ch Overlay", (5, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.imshow("all_channels_overlay", vis_all)

    # 2. 64 通道網格圖（8 x 8）
    show_ch = min(max_grid_channels, num_ch)
    rows = int(np.ceil(show_ch / cols))
    tiles = []

    for idx in range(rows * cols):
        if idx < show_ch:
            ch_2d = hm_channels[idx]
            if overlay_on_img:
                tile = _heatmap_to_overlay_cv2(img_resized, ch_2d, alpha=0.55, colormap=cv2.COLORMAP_JET)
            else:
                ch_u8 = (np.clip(ch_2d, 0.0, 1.0) * 255).astype(np.uint8)
                tile = cv2.applyColorMap(ch_u8, cv2.COLORMAP_JET)

            # 標上通道編號與該通道最大值，方便對照
            max_val = float(ch_2d.max())
            cv2.putText(
                tile,
                f"c{idx}:{max_val:.2f}",
                (2, 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.3,
                (255, 255, 255),
                1,
            )
        else:
            tile = np.zeros((h_hm, w_hm, 3), dtype=np.uint8)

        tiles.append(tile)

    grid_rows = []
    for r in range(rows):
        row_img = np.hstack(tiles[r * cols:(r + 1) * cols])
        grid_rows.append(row_img)
    grid_img = np.vstack(grid_rows)

    # 若單格太小，整體等比放大一點比較好觀察
    if max(h_hm, w_hm) < 96:
        grid_img = cv2.resize(
            grid_img,
            (grid_img.shape[1] * 2, grid_img.shape[0] * 2),
            interpolation=cv2.INTER_NEAREST,
        )

    cv2.imshow("grid_64_channels", grid_img)


def visualize_data_and_heatmap(
    image,
    pts_2,
    hm,
    show_corners=True,
    show_centers=True,
    single_channel_idx=None,
    save_path=None,
):
    """
    繪製原始影像、標註點／中心點與高斯熱圖
    - image: (H, W) 或 (H, W, C) 或 (C, H, W)
    - pts_2: (68, 2) 座標陣列 (x, y)
    - hm: (num_classes, H, W) 高斯熱圖
    - single_channel_idx: 若想看特定某一通道 (例如 0~16)，可傳入整數；None 則顯示最大投影總覽
    """
    # 整理影像維度為 (H, W) 或 (H, W, C)
    img = np.asarray(image)
    if img.ndim == 3 and img.shape[0] in (1, 3) and img.shape[-1] not in (1, 3):
        img = np.transpose(img, (1, 2, 0))
    if img.ndim == 3 and img.shape[-1] == 1:
        img = img[:, :, 0]

    img_h, img_w = img.shape[:2]
    hm_h, hm_w = hm.shape[1], hm.shape[2]

    if hm.shape[0] == 1:
        hm_raw = hm[0]
        hm_title = "Gaussian Heatmap (num_classes=1)"
    elif single_channel_idx is not None:
        hm_raw = hm[single_channel_idx]
        hm_title = f"Gaussian Heatmap (Channel {single_channel_idx})"
    else:
        hm_raw = np.max(hm, axis=0)
        hm_title = f"Gaussian Heatmap Max-Projection ({hm.shape[0]} ch)"

    if (hm_h, hm_w) != (img_h, img_w):
        hm_vis = cv2.resize(
            hm_raw.astype(np.float32),
            (img_w, img_h),
            interpolation=cv2.INTER_LINEAR,
        )
    else:
        hm_vis = hm_raw

    # 計算 17 節椎體中心點
    centers = np.array(
        [np.mean(pts_2[4 * k : 4 * k + 4], axis=0) for k in range(17)],
        dtype=np.float32,
    )

    # 決定要畫哪一張熱圖
    if hm.shape[0] == 1:
        hm_vis = hm[0]
        hm_title = "Gaussian Heatmap (num_classes=1)"
    elif single_channel_idx is not None:
        hm_vis = hm[single_channel_idx]
        hm_title = f"Gaussian Heatmap (Channel {single_channel_idx})"
    else:
        hm_vis = np.max(hm, axis=0)
        hm_title = f"Gaussian Heatmap"

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    # 1. 原始影像 + 標註點
    axes[0].imshow(img, cmap="gray" if img.ndim == 2 else None)
    if show_corners:
        axes[0].scatter(pts_2[:, 0], pts_2[:, 1], s=14, c="cyan", label="68 Corners")
    if show_centers:
        axes[0].scatter(
            centers[:, 0], centers[:, 1], s=28, c="red", marker="x", label="17 Centers"
        )
    axes[0].set_title("Image + Label")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.02),
            ncol=2,
            fontsize=8,
            frameon=True,)
    axes[0].axis("off")

    # 2. 高斯熱圖
    im_hm = axes[1].imshow(hm_vis, cmap="jet", vmin=0.0, vmax=1.0)
    axes[1].set_title(hm_title)
    axes[1].axis("off")
    plt.colorbar(im_hm, ax=axes[1], fraction=0.046, pad=0.04)

    # 3. 熱圖疊加在影像上
    axes[2].imshow(img, cmap="gray" if img.ndim == 2 else None)
    axes[2].imshow(hm_vis, cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
    if show_centers:
        axes[2].scatter(centers[:, 0], centers[:, 1], s=20, c="white", marker=".")
    axes[2].set_title("Image + Heatmap")
    axes[2].axis("off")

    plt.tight_layout()
    print("img shape:", img.shape)
    print("pts_2 x min/max:", pts_2[:, 0].min(), pts_2[:, 0].max())
    print("pts_2 y min/max:", pts_2[:, 1].min(), pts_2[:, 1].max())
    print("hm shape:", hm.shape)
    if save_path:
        plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()