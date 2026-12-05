import torch
import numpy as np
from models import spinal_net
import decoder
import os
from dataset import BaseDataset
import val
import time
import cobb_evaluate

def apply_mask(image, mask, alpha=0.5):
    """Apply the given mask to the image.
    """
    color = np.random.rand(3)
    for c in range(3):
        image[:, :, c] = np.where(mask == 1,
                                  image[:, :, c] *
                                  (1 - alpha) + alpha * color[c] * 255,
                                  image[:, :, c])
    return image

class Network(object):
    def __init__(self, args):
        torch.manual_seed(317)
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        heads = {
                        'hm': args.num_classes,             # 脊椎熱圖
                        'reg': 2 * args.num_classes,        # 脊椎關鍵點偏移量
                        'wh': 2 * 4 * args.num_classes,     # 脊椎關鍵點與中心點的距離
                        }

        # 設定模型骨幹
        self.arch = args.arch 

        if self.arch == 'spine_unet':
            print("==== 使用 SpineUNet (UNet) 訓練 ====")
            self.model = spinal_net.SpineUNet(
                                                heads=heads,                # 模型預測分支
                                                down_ratio=args.down_ratio, # 下採樣縮小倍率
                                                final_kernel=1,             # 輸出卷積核大小
                                                head_conv=256               # 最終輸出的隱藏層通道數
                ) 
        elif self.arch == 'spine_net':
            print("==== 使用 SpineNet (ResNet) 訓練 ====")
            self.model = spinal_net.SpineNet(
                                            heads=heads,                # 模型預測分支
                                            pretrained=True,            # 開啟育訓練權重
                                            down_ratio=args.down_ratio, # 下採樣縮小倍率
                                            final_kernel=1,             # 輸出卷積核大小
                                            head_conv=256               # 最終輸出的隱藏層通道數
                )
        
        self.num_classes = args.num_classes
        self.decoder = decoder.DecDecoder(K=args.K, conf_thresh=args.conf_thresh)
        self.dataset = {'spinal': BaseDataset}

    def load_model(self, model, resume):
        checkpoint = torch.load(resume, map_location=lambda storage, loc: storage)
        print('loaded weights from {}, epoch {}'.format(resume, checkpoint['epoch']))
        state_dict_ = checkpoint['model_state_dict']
        model.load_state_dict(state_dict_, strict=False)
        return model


    def eval(self, args, save):
        save_path = 'weights_'+args.dataset
        self.model = self.load_model(self.model, os.path.join(save_path, args.resume))
        self.model = self.model.to(self.device)
        self.model.eval()

        dataset_module = self.dataset[args.dataset]
        dsets = dataset_module(data_dir=args.data_dir,
                               phase='test',
                               input_h=args.input_h,
                               input_w=args.input_w,
                               down_ratio=args.down_ratio)

        data_loader = torch.utils.data.DataLoader(dsets,
                                                  batch_size=1,
                                                  shuffle=False,
                                                  num_workers=1,
                                                  pin_memory=True)

        mean_err_pts_list = []
        max_err_pts_list = []
        min_err_pts_list = []
        mre_pts_list = []
        mre_verts_list = []
        mean_err_verts_list = []
        pck_pts_list = []
        pck_verts_list = []

        for cnt, data_dict in enumerate(data_loader):
            images = data_dict['images'][0]
            img_id = data_dict['img_id'][0]
            images = images.to('cuda')
            print('processing {}/{} image ...'.format(cnt, len(data_loader)))

            with torch.no_grad():
                output = self.model(images)
                hm = output['hm']
                wh = output['wh']
                reg = output['reg']
            torch.cuda.synchronize(self.device)
            pts2 = self.decoder.ctdet_decode(hm, wh, reg)   # 17, 11
            pts0 = pts2.copy()
            pts0[:,:10] *= args.down_ratio
            x_index = range(0,10,2)
            y_index = range(1,10,2)
            ori_image = dsets.load_image(dsets.img_ids.index(img_id)).copy()
            h,w,c = ori_image.shape
            pts0[:, x_index] = pts0[:, x_index]/args.input_w*w
            pts0[:, y_index] = pts0[:, y_index]/args.input_h*h
            # sort the y axis
            sort_ind = np.argsort(pts0[:,1])
            pts0 = pts0[sort_ind]

            pred_pts = torch.from_numpy(np.asarray(pts0[:,2:10], np.float32)).to(self.device)
            gt_pts = torch.from_numpy(np.asarray(dsets.load_gt_pts(dsets.load_annoFolder(img_id)), np.float32)).to(self.device)

            valid = val.validate(pred_pts, gt_pts, args.down_ratio, threshold_pixel=15)

            mean_err_pts_list.append(valid.mean_err_pts)
            max_err_pts_list.append(valid.max_err_pts)
            min_err_pts_list.append(valid.min_err_pts)
            mre_pts_list.append(valid.mre_pts)
            mre_verts_list.append(valid.mre_verts)
            mean_err_verts_list.append(valid.mean_err_verts)
            pck_pts_list.append(valid.pck_pts)
            pck_verts_list.append(valid.pck_verts)
        print(pck_verts_list)
        mean_err_pts = np.mean(mean_err_pts_list)
        max_err_pts = np.max(max_err_pts_list)
        min_err_pts = np.min(min_err_pts_list)
        mre_pts = np.mean(mre_pts_list)
        mre_verts = torch.stack(mre_verts_list).mean(dim=0)
        mean_err_verts = torch.stack(mean_err_verts_list).mean(dim=0)
        pck_pts = np.mean(pck_pts_list)
        pck_verts = np.mean(pck_verts_list)

        print('mean_err_pts is {}'.format(mean_err_pts))
        print('max_err_pts is {}'.format(max_err_pts))
        print('min_err_pts is {}'.format(min_err_pts))
        print('mre_pts is {}'.format(mre_pts))
        print('mre_verts is {}'.format(mre_verts))
        print('mean_err_verts is {}'.format(mean_err_verts))
        print('pck_pts is {}'.format(pck_pts))
        print('pck_verts is {}'.format(pck_verts))

