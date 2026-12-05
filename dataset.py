import os
import torch.utils.data as data
import pre_proc
import cv2
from scipy.io import loadmat
import numpy as np
import draw_gaussian


# 影像左上角的座標為 (0, 0)，往右遞增與往下遞增`
# 取得標住的四個 points，並重新進行排序
# 標註時無須注意其標註點上下左右的順序，不過由於脊椎側彎可能會有嚴重扭轉的問題，因此此方法可能不適用（？）
def rearrange_pts(pts):
    boxes = []
    for k in range(0, len(pts), 4):
        pts_4 = pts[k:k+4,:] # 儲存每個脊椎四個角落的 points，形成一個二維矩陣`

        # 使用 x 座標來區分四個角落的左與右（前兩個為左方，後兩個為右方）
        x_inds = np.argsort(pts_4[:, 0])
        pt_l = np.asarray(pts_4[x_inds[:2], :])
        pt_r = np.asarray(pts_4[x_inds[2:], :])

        # 將原先左右分好的兩個點，再次區分成上與下（左、右方兩個組別的第一個點為上，第二個點為下）
        y_inds_l = np.argsort(pt_l[:,1])
        y_inds_r = np.argsort(pt_r[:,1])
        tl = pt_l[y_inds_l[0], :] # top left
        bl = pt_l[y_inds_l[1], :] # bottom left
        tr = pt_r[y_inds_r[0], :] # top right
        br = pt_r[y_inds_r[1], :] # bottom right

        # boxes.append([tl, tr, bl, br])
        boxes.append(tl)
        boxes.append(tr)
        boxes.append(bl)
        boxes.append(br)
    return np.asarray(boxes, np.float32)


class BaseDataset(data.Dataset):
    def __init__(self, data_dir, phase, num_classes=None, input_h=None, input_w=None, down_ratio=4):
        super(BaseDataset, self).__init__()
        self.data_dir = data_dir                                    # 資料集根目錄
        self.phase = phase                                          # 執行階段（train, test, eval）
        self.input_h = input_h                                      # 影像輸入高度
        self.input_w = input_w                                      # 影像輸入寬度
        self.down_ratio = down_ratio                                # 影像下採樣率
        self.class_name = ['__background__', 'cell']
        self.num_classes = num_classes                                # 關鍵點總數（4*17）
        self.img_dir = os.path.join(data_dir, 'data', self.phase)   # 取得影像的檔案夾
        self.img_ids = sorted(os.listdir(self.img_dir))             # 將影像檔案夾中的所有檔案進行排序

    def load_image(self, index):                                    # 載入並讀取 image
        image = cv2.imread(os.path.join(self.img_dir, self.img_ids[index]))
        return image

    def load_gt_pts(self, annopath):                                # 載入標註的 point，並且重新排序
        pts = loadmat(annopath)['p2']   # num x 2 (x,y)
        pts = rearrange_pts(pts)
        return pts

    def load_annoFolder(self, img_id):                              # 載入標註檔案的資料夾
        return os.path.join(self.data_dir, 'labels', self.phase, img_id+'.mat')

    def load_annotation(self, index):                               # 取得 img_id，並根據此筆資料執行 load_gt_pts 與 load_annoFolder
        img_id = self.img_ids[index]
        annoFolder = self.load_annoFolder(img_id)
        pts = self.load_gt_pts(annoFolder)
        return pts

    def __getitem__(self, index):                                   # 從 dataset 中取得每一筆訓練資料，並丟給 dataloader 進行訓練
    
        img_id = self.img_ids[index]
        image = self.load_image(index)
        if self.phase == 'test':        # 執行階段為 test phase
            images = pre_proc.processing_test(image=image, input_h=self.input_h, input_w=self.input_w)
            return {'images': images, 'img_id': img_id}
        else:                           # 執行階段為 train phase 或 eval phase 
            aug_label = False
            if self.phase == 'train':
                aug_label = True # True
            pts = self.load_annotation(index)   # num_obj x h x w
            out_image, pts_2 = pre_proc.processing_train(image=image,
                                                         pts=pts,
                                                         image_h=self.input_h,
                                                         image_w=self.input_w,
                                                         down_ratio=self.down_ratio,
                                                         aug_label=aug_label,
                                                         img_id=img_id)
            
            
            data_dict = pre_proc.generate_ground_truth(image=out_image,
                                                       pts_2=pts_2,
                                                       image_h=self.input_h//self.down_ratio,
                                                       image_w=self.input_w//self.down_ratio,
                                                       img_id=img_id,
                                                       num_classes=self.num_classes)

            data_dict['pts_2'] = pts_2
            # draw_gaussian.visualize_data_and_heatmap(image=image, pts_2=pts,hm=data_dict['hm'])
            return data_dict

    def __len__(self): # 回傳影像的長度
        return len(self.img_ids)
