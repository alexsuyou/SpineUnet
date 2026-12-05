import torch
import numpy as np
from models import spinal_net
import cv2
import decoder
import os
from dataset import BaseDataset
import draw_points
import draw_gaussian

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
        # heat map channel == 17
        heads = {
                'hm': args.num_classes,             # 脊椎熱圖
                'reg': 2 * args.num_classes,        # 脊椎關鍵點偏移量
                'wh': 2 * 4 * args.num_classes,     # 脊椎關鍵點與中心點的距離
                }
        '''
        # heatmap channel == 1
        heads = {
                    'hm': args.num_classes,    # 脊椎熱圖
                    'reg': 2*args.num_classes, # 脊椎關鍵點偏移量
                    'wh': 2*4,                 # 脊椎關鍵點與中心點的距離
                }
        '''

        # 設定模型骨幹
        self.arch = args.arch

        if self.arch == 'spine_unet':
            print("==== 使用 SpineUNet (UNet) 測試 ====")
            self.model = spinal_net.SpineUNet(
                                                heads=heads,                # 模型預測分支
                                                down_ratio=args.down_ratio, # 下採樣縮小倍率
                                                final_kernel=1,             # 輸出卷積核大小
                                                head_conv=256               # 最終輸出的隱藏層通道數
                ) 
        elif self.arch == 'spine_net':
            print("==== 使用 SpineNet (ResNet) 測試 ====")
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

    def map_mask_to_image(self, mask, img, color=None):
        if color is None:
            color = np.random.rand(3)
        mask = np.repeat(mask[:, :, np.newaxis], 3, axis=2)
        mskd = img * mask
        clmsk = np.ones(mask.shape) * mask
        clmsk[:, :, 0] = clmsk[:, :, 0] * color[0] * 256
        clmsk[:, :, 1] = clmsk[:, :, 1] * color[1] * 256
        clmsk[:, :, 2] = clmsk[:, :, 2] * color[2] * 256
        img = img + 1. * clmsk - 1. * mskd
        return np.uint8(img)


    def test(self, args, save):
        '''
        current_dir = os.path.dirname(os.path.abspath(__file__)) # New
        save_path = 'weights_'+args.dataset
        self.model = self.load_model(self.model, os.path.join(current_dir, save_path, args.resume))
        self.model = self.model.to(self.device)
        self.model.eval()'''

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
                                                  num_workers=1, # child process we open
                                                  pin_memory=True)


        zoom_scale = 0.9  # 滑鼠滾輪控制的等比縮放倍率


        def on_mouse_wheel(event, x, y, flags, param):
            global zoom_scale
            if event == cv2.EVENT_MOUSEWHEEL:
                if flags > 0:
                    zoom_scale = min(zoom_scale * 1.15, 5.0)   # 往上滾：等比例放大
                else:
                    zoom_scale = max(zoom_scale / 1.15, 0.3)   # 往下滾：等比例縮小


        def resize_equal_ratio(img, base_scale=1.0, user_scale=1.0):
            h, w = img.shape[:2]
            total_scale = base_scale * user_scale  # 寬與高乘同一個倍率，絕不等比
            new_w = max(1, int(round(w * total_scale)))
            new_h = max(1, int(round(h * total_scale)))
            interp = cv2.INTER_CUBIC if total_scale >= 1.0 else cv2.INTER_AREA
            return cv2.resize(img, (new_w, new_h), interpolation=interp)


        for cnt, data_dict in enumerate(data_loader):
            images = data_dict['images'][0]
            img_id = data_dict['img_id'][0]
            images = images.to('cuda')
            print('processing {}/{} image ... {}'.format(cnt, len(data_loader), img_id))
            with torch.no_grad():
                output = self.model(images)
                hm = output['hm']
                wh = output['wh']
                reg = output['reg']

            torch.cuda.synchronize(self.device)  # Synchronize execution: CPU will execute unitl GPU finish
            pts2 = self.decoder.ctdet_decode(hm, wh, reg)  # 17, 11(c)
            pts0 = pts2.copy()
            pts0[:, :10] *= args.down_ratio  # restore 5 points in 17 spine

            print('totol pts num is {}'.format(len(pts2)))

            ori_image = dsets.load_image(dsets.img_ids.index(img_id))
            ori_image_regress = cv2.resize(ori_image, (args.input_w, args.input_h))
            ori_image_points = ori_image_regress.copy()

            # draw guassian map
            pred_hm_np = hm[0].detach().cpu().numpy()
            draw_gaussian.visualize_all_and_64_channels_cv2(
                img_bgr=ori_image,
                hm_channels=pred_hm_np,
                max_grid_channels=64,
                cols=8,
                overlay_on_img=False,  # 設 True 可把每格都疊上原圖
            )

            h, w, c = ori_image.shape
            pts0 = np.asarray(pts0, np.float32)
            # pts0[:,0::2] = pts0[:,0::2]/args.input_w*w
            # pts0[:,1::2] = pts0[:,1::2]/args.input_h*h
            sort_ind = np.argsort(pts0[:, 1])
            pts0 = pts0[sort_ind]

            ori_image_regress, ori_image_points = draw_points.draw_landmarks_regress_test(
                pts0,
                ori_image_regress,
                ori_image_points,
            )

            # 初始先等比縮放至高度不超過 820，確保能看到第 16、17 節
            base_scale_regress = min(820.0 / ori_image_regress.shape[0], 1.0)
            base_scale_points = min(820.0 / ori_image_points.shape[0], 1.0)

            cv2.namedWindow('ori_image_regress', cv2.WINDOW_AUTOSIZE)
            cv2.namedWindow('ori_image_points', cv2.WINDOW_AUTOSIZE)
            cv2.setMouseCallback('ori_image_regress', on_mouse_wheel)
            cv2.setMouseCallback('ori_image_points', on_mouse_wheel)

            while True:
                disp_regress = resize_equal_ratio(ori_image_regress, base_scale_regress, zoom_scale)
                disp_points = resize_equal_ratio(ori_image_points, base_scale_points, zoom_scale)

                cv2.imshow('ori_image_regress', disp_regress)
                cv2.imshow('ori_image_points', disp_points)

                key = cv2.waitKey(30) & 0xFF
                if key == ord('q'):
                    cv2.destroyAllWindows()
                    exit()
                elif key != 255:  # 按其他任意鍵（例如 Enter 或空白鍵）切換下一張影像
                    break