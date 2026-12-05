import cv2
import torch
from draw_gaussian import *
import transform
import math

# 影像像素值轉換與維度轉換
def processing_test(image, input_h, input_w):
    image = cv2.resize(image, (input_w, input_h))                               # 影像縮放
    out_image = image.astype(np.float32) / 255.                                 # 正規化（像素值為 0 ~ 255）
    out_image = out_image - 0.5                                                 # 中心化（像素值為 -0.5 ~ 0.5）
    out_image = out_image.transpose(2, 0, 1).reshape(1, 3, input_h, input_w)    # 將 H,W,C (cv2 格式)轉成 C,H,W (Pytorch 格式)，並 reshape 成為 B, C, H, W 的四個維度 (卷積層格式)
    out_image = torch.from_numpy(out_image)                                     # 將 numpy 格式轉成 tensor 格式
    return out_image


def draw_spinal(pts, out_image):
    colors = [(0, 0, 255), (0, 255, 255), (255, 0, 255), (0, 255, 0)]
    for i in range(4):
        cv2.circle(out_image, (int(pts[i, 0]), int(pts[i, 1])), radius=3, color=colors[i], thickness=1, lineType=1)                                                                 # 繪製四個角落點
        cv2.putText(out_image, '{}'.format(i+1), (int(pts[i, 0]), int(pts[i, 1])),
                    cv2.FONT_HERSHEY_SIMPLEX, fontScale=0.3, color=(0,0,0),thickness=1,lineType=1)                                                     # 繪製點的數字
    for i,j in zip([0,1,2,3], [1,2,3,0]):
        cv2.line(out_image,
                 (int(pts[i, 0]), int(pts[i, 1])),
                 (int(pts[j, 0]), int(pts[j, 1])),
                 color=colors[i], thickness=1, lineType=1)                          # 繪製點與點之間的線條
    return out_image


def rearrange_pts(pts):                         # 排序四個角落點，並加上中心點
    # rearrange left right sequence
    boxes = []
    centers = []
    for k in range(0, len(pts), 4):
        pts_4 = pts[k:k+4,:]
        x_inds = np.argsort(pts_4[:, 0])
        pt_l = np.asarray(pts_4[x_inds[:2], :])
        pt_r = np.asarray(pts_4[x_inds[2:], :])
        y_inds_l = np.argsort(pt_l[:,1])
        y_inds_r = np.argsort(pt_r[:,1])
        tl = pt_l[y_inds_l[0], :]
        bl = pt_l[y_inds_l[1], :]
        tr = pt_r[y_inds_r[0], :]
        br = pt_r[y_inds_r[1], :]
        # boxes.append([tl, tr, bl, br])
        boxes.append(tl)
        boxes.append(tr)
        boxes.append(bl)
        boxes.append(br)
        centers.append(np.mean(pts_4, axis=0))  # 計算四個點的平均（axis = 0 表示以欄來計算平均）
    bboxes = np.asarray(boxes, np.float32)
    # rearrange top to bottom sequence
    centers = np.asarray(centers, np.float32)
    sort_tb = np.argsort(centers[:,1])          # 將 center 由小到大進行排序，其中 sort_tb 裡面儲存的是 center 由上到下依序的 index
    new_bboxes = []
    for sort_i in sort_tb:
        new_bboxes.append(bboxes[4*sort_i, :])
        new_bboxes.append(bboxes[4*sort_i+1, :])
        new_bboxes.append(bboxes[4*sort_i+2, :])
        new_bboxes.append(bboxes[4*sort_i+3, :])
    new_bboxes = np.asarray(new_bboxes, np.float32)
    return new_bboxes


def generate_ground_truth(image,
                          pts_2,
                          image_h,
                          image_w,
                          img_id,
                          num_classes):
    hm = np.zeros((num_classes, image_h, image_w), dtype=np.float32)     # 關鍵點熱力圖：記錄點脊椎中心的位置與高斯分佈
    wh = np.zeros((17, 2*4 * num_classes), dtype=np.float32)                 # 尺寸/幾何特徵：紀錄每個錐體四個角落點與中心偏差量 (w, h)
    reg = np.zeros((17, 2 * num_classes), dtype=np.float32)                  # 座標偏移量：修正下採樣時，中心點產生的像素級量化誤差
    ind = np.zeros((17), dtype=np.int64)                       # 扁平化索引：記錄 17 個點在拉平後畫布中的位置
    reg_mask = np.zeros((17), dtype=np.uint8)                  # 有效性遮罩：標記這 17 個點哪些真實存在、需計算 Loss

    # 檢查標註點是否有標註超過影像
    if pts_2[:,0].max()>image_w:
        print('w is big', pts_2[:,0].max())
    if pts_2[:,1].max()>image_h:
        print('h is big', pts_2[:,1].max())

    # 檢查標註點是否為 68 個
    if pts_2.shape[0]!=68:
        print('ATTENTION!! image {} pts does not equal to 68!!! '.format(img_id))

    for k in range(17):
        pts = pts_2[4*k:4*k+4,:]
        bbox_h = np.mean([np.sqrt(np.sum((pts[0,:]-pts[2,:])**2)),
                          np.sqrt(np.sum((pts[1,:]-pts[3,:])**2))])         # 計算每個椎體的高度：（左 + 右） / 2
        bbox_w = np.mean([np.sqrt(np.sum((pts[0,:]-pts[1,:])**2)),
                          np.sqrt(np.sum((pts[2,:]-pts[3,:])**2))])         # 計算每個椎體的寬度：（上 + 下） / 2
        cen_x, cen_y = np.mean(pts, axis=0)
        ct = np.asarray([cen_x, cen_y], dtype=np.float32)
        ct_int = ct.astype(np.int32)
        radius = gaussian_radius((math.ceil(bbox_h), math.ceil(bbox_w)))    # 高斯熱力圖的半徑
        radius = max(0, int(radius))
        
        
        if num_classes > 1: 
            draw_umich_gaussian(hm[k,:,:], ct_int, radius=radius) # 高斯熱力圖繪製
            ind[k] = ct_int[1] * image_w + ct_int[0]  # center 在影像以 row-major 儲存時的位置
            reg[k, 2 * k : 2 * k + 2] = ct - ct_int
            reg_mask[k] = 1
            for i in range(4):
                wh[k, 8 * k + 2 * i : 8 * k + 2 * i + 2] = ct - pts[i, :]
        else:
            draw_umich_gaussian(hm[0,:,:], ct_int, radius=radius)
            ind[k] = ct_int[1] * image_w + ct_int[0]  # center 在影像以 row-major 儲存時的位置
            reg[k] = ct - ct_int
            reg_mask[k] = 1
            for i in range(4):
                wh[k, 2 * i : 2 * i + 2] = ct - pts[i, :]

    

    ret = {'input': image,
           'hm': hm,
           'ind': ind,
           'reg': reg,
           'wh': wh,
           'reg_mask': reg_mask,
           }

    return ret

# def filter_pts(pts, w, h):
#     pts_new = []
#     for pt in pts:
#         if any(pt) < 0 or pt[0] > w - 1 or pt[1] > h - 1:
#             continue
#         else:
#             pts_new.append(pt)
#     return np.asarray(pts_new, np.float32)

# Data Argumentation
def processing_train(image,                         # 原始影像
                     pts,                           # 影像標註點
                     image_h,                       # 網路的影像高度
                     image_w,                       # 網路的影像寬度
                     down_ratio,                    # 下採樣率
                     aug_label,                     # 是否進行影像增強
                     img_id):                       # 影像編號
    # filter pts ----------------------------------------------------
    h,w,c = image.shape
    # pts = filter_pts(pts, w, h)
    # ---------------------------------------------------------------
    data_aug = {'train': transform.Compose([transform.ConvertImgFloat(),                        # 整數轉成浮點數
                                            transform.PhotometricDistort(),                     # 影像光度調整
                                            transform.Expand(max_scale=1.5, mean=(0, 0, 0)),    # 影像擴增
                                            transform.RandomMirror_w(),                         # 影像隨機水平反轉
                                            transform.Resize(h=image_h, w=image_w)]),
                'val': transform.Compose([transform.ConvertImgFloat(),
                                          transform.Resize(h=image_h, w=image_w)])}
    if aug_label:
        out_image, pts = data_aug['train'](image.copy(), pts)
    else:
        out_image, pts = data_aug['val'](image.copy(), pts)
        # print(pts)

    out_image = np.clip(out_image, a_min=0., a_max=255.)        # 像素值截斷：將數值限制在 0~255 區間中
    out_image = np.transpose(out_image / 255. - 0.5, (2,0,1))   # 轉換影像的 H, W, C  -> C, H, W
    pts = rearrange_pts(pts)
    pts2 = transform.rescale_pts(pts, down_ratio=down_ratio)
    return np.asarray(out_image, np.float32), pts2

