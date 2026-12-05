import sys
import torch
import torch.nn as nn
import os
import numpy as np
from models import spinal_net
#from models import spine_unet
import decoder
import loss
from dataset import BaseDataset
from tqdm import tqdm
import val
import time

# batch package mechanism
def collater(data):
    out_data_dict = {}
    for name in data[0]:
        out_data_dict[name] = []
    for sample in data:
        for name in sample:
            out_data_dict[name].append(torch.from_numpy(sample[name]))
    for name in out_data_dict:
        out_data_dict[name] = torch.stack(out_data_dict[name], dim=0)
    return out_data_dict

class Network(object):
    def __init__(self, args):
        torch.manual_seed(317) # 設定亂樹種子碼，確保實驗的再現性
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        
        # 設定模型的三個輸出預測分支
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
        
        # 設定要偵測的脊椎類別數目
        self.num_classes = args.num_classes
        # 設定後處理解碼器
        self.decoder = decoder.DecDecoder(K=args.K, conf_thresh=args.conf_thresh)
        # 設定資料集
        self.dataset = {'spinal': BaseDataset}

    # 儲存模型權重
    def save_model(self, path, epoch, model, optimizer=None, schedular=None):
        # 檢查模型是否被 DataParallel 包裝 （多 GPU 訓練模式）
        if isinstance(model, torch.nn.DataParallel): # Multiple GPU
            model_state_dict = model.module.state_dict()
        else: # Single GPU
            model_state_dict = model.state_dict()
        data = {'epoch': epoch, 'model_state_dict': model_state_dict}
        if optimizer is not None:
            data["optimizer_state_dict"] = optimizer.state_dict()
        if schedular is not None:
            data["schedular_state_dict"] = schedular.state_dict()
        torch.save(data, path)

    # 載入模型權重
    def load_model(self, model, resume, strict=True):
        checkpoint = torch.load(resume, map_location=lambda storage, loc: storage)
        
        # load last epoch
        last_epoch = checkpoint["epoch"]

        print('loaded weights from {}, epoch {}'.format(resume, last_epoch))

        # load model weight 
        state_dict_ = checkpoint['model_state_dict']
        state_dict = {}

        for k in state_dict_:
            if k.startswith('module') and not k.startswith('module_list'):
                state_dict[k[7:]] = state_dict_[k]
            else:
                state_dict[k] = state_dict_[k]
        model_state_dict = model.state_dict()

        if not strict:
            for k in state_dict:
                if k in model_state_dict:
                    if state_dict[k].shape != model_state_dict[k].shape:
                        print('Skip loading parameter {}, required shape{}, ' \
                              'loaded shape{}.'.format(k, model_state_dict[k].shape, state_dict[k].shape))
                        state_dict[k] = model_state_dict[k]
                else:
                    print('Drop parameter {}.'.format(k))
            for k in model_state_dict:
                if not (k in state_dict):
                    print('No param {}.'.format(k))
                    state_dict[k] = model_state_dict[k]
        model.load_state_dict(state_dict, strict=False)

        # load model optimizer
        if checkpoint["optimizer_state_dict"] is not None:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            for state in self.optimizer.state.values():
                for k, v in state.items():
                    if isinstance(v, torch.Tensor):
                        state[k] = v.to(self.device)
        # load model schedular
        if checkpoint["schedular_state_dict"] is not None:
            self.scheduler.load_state_dict(checkpoint["schedular_state_dict"])

        print('loaded weights finish')
        
        return last_epoch, model


    # 訓練網路
    def train_network(self, args):
        current_time = time.localtime()
        folder_name = time.strftime("%Y-%m-%d_%H-%M-%S", current_time)
        save_path = 'weights_' + args.dataset
        save_path = os.path.join(save_path, "checkpoint_" + folder_name)
        torch.autograd.set_detect_anomaly(True) # anomaly detect
        if not os.path.exists(save_path):
            os.mkdir(save_path)

        self.optimizer = torch.optim.Adam(self.model.parameters(), args.init_lr)
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, gamma=0.96, last_epoch=-1) # eponential adjust lr every epoch

        start_epoch = 1
        # when resume parameter entered, we can load model from the self.model
        if hasattr(args, 'resume') and args.resume:
            print(f"loading resume training model weights: {args.resume} ...")
            # 呼叫類別內建的 load_model 函式
            last_epoch, self.model = self.load_model(self.model, resume=args.resume, strict=True)
            start_epoch = last_epoch + 1
            
       
        if args.ngpus>0:
            if torch.cuda.device_count() > 1:
                print("Let's use", torch.cuda.device_count(), "GPUs!")
                self.model = nn.DataParallel(self.model)

        self.model.to(self.device)


        criterion = loss.LossAll(args.num_classes)
        print('Setting up data...')

        dataset_module = self.dataset[args.dataset]

        dsets = {x: dataset_module(data_dir=args.data_dir,
                                   phase=x,
                                   num_classes=args.num_classes,
                                   input_h=args.input_h,
                                   input_w=args.input_w,
                                   down_ratio=args.down_ratio)
                 for x in ['train', 'val']}

        dsets_loader = {'train': torch.utils.data.DataLoader(dsets['train'],
                                                             batch_size=args.batch_size,
                                                             shuffle=True,
                                                             num_workers=args.num_workers, # child process we open
                                                             pin_memory=True,
                                                             drop_last=True,
                                                             collate_fn=collater), # user-type batch package mechanism

                        'val':torch.utils.data.DataLoader(dsets['val'],
                                                          batch_size=1,
                                                          shuffle=False,
                                                          num_workers=1,
                                                          pin_memory=True,
                                                          collate_fn=collater)}

        print('Starting training...')
        train_loss = []
        val_loss = []
        val_metrics = []
        val_title = "epoch | pts mean err(px) | pts max err(px) | pts min err(px) | pts mre err(px) | pts pck(%) | verts mean err(px) | verts mre err(px) | verts pck(%)\n"
        val_metrics.append(val_title)
        # Early stop mechanism parameter
        best_val_loss = float("inf")
        min_delta = 0.00001  
        patience = 15  
        patience_counter = 0
        for epoch in range(start_epoch, args.num_epoch + 1):
            print('-'*10)
            print('Epoch: {}/{} '.format(epoch, args.num_epoch))

            #val_epoch_loss, epoch_valid_metrics = self.run_epoch(args=args,
            #                                        phase='val',
            #                                        data_loader=dsets_loader['val'],
            #                                        criterion=criterion)
            
            train_epoch_loss = self.run_epoch(args=args,
                                        phase='train',
                                        data_loader=dsets_loader['train'],
                                        criterion=criterion,
                                        epoch=epoch)
            train_loss.append(train_epoch_loss)
            self.scheduler.step()

            val_epoch_loss, epoch_valid_metrics = self.run_epoch(args=args,
                                        phase='val',
                                        data_loader=dsets_loader['val'],
                                        criterion=criterion,
                                        epoch=epoch)
            val_loss.append(val_epoch_loss)
            val_metrics.append(f"Epoch: {epoch} | " + epoch_valid_metrics)
                        

            np.savetxt(os.path.join(save_path, 'train_loss.txt'), train_loss, fmt='%.6f')
            np.savetxt(os.path.join(save_path, 'val_loss.txt'), val_loss, fmt='%.6f')
            np.savetxt(os.path.join(save_path, 'val_metrics.txt'), val_metrics, fmt='%s')

            # save last epcoh
            self.save_model(os.path.join(save_path, 'model_last_{}.pth'.format(args.arch)), epoch, self.model, self.optimizer, self.scheduler)

            # save fist and each 10 epoch
            if epoch % 10 == 0 or epoch ==1:
                self.save_model(os.path.join(save_path, 'model_{}_{}.pth'.format(epoch, args.arch)), epoch, self.model)

            # save the best model with early stop mechanism
            current_val_loss = val_epoch_loss
            if current_val_loss < (best_val_loss - min_delta):
                best_val_loss = current_val_loss
                patience_counter = 0
                self.save_model(os.path.join(save_path, 'model_best_{}.pth'.format(args.arch)), epoch, self.model)
            else:
                patience_counter += 1
                if patience_counter % 5 == 0:
                    print(f"Model Plateau in {patience_counter} epochs")
            if patience_counter == patience:
                print("Model no longer improve...")
                print("Stop training!!!")
                break

            '''
            if len(val_loss)>1:
                if val_loss[-1]<np.min(val_loss[:-1]):
                    self.save_model(os.path.join(save_path, 'model_best_{}.pth'.format(args.arch)), epoch, self.model)
            '''
    def run_epoch(self, args, phase, data_loader, criterion, epoch):
        if phase == 'train':
            self.model.train()
        else:
            self.model.eval()

        pbar = tqdm(data_loader, desc=f"[{phase.upper()}]", leave=True)

        running_loss = 0.
        running_valid = val.VAL_CLASS().to(device=self.device)

        for data_dict in pbar:
            

            for name in data_dict:
                data_dict[name] = data_dict[name].to(device=self.device)
                #print(data_dict.keys())
                

            if phase == 'train':
                self.optimizer.zero_grad()  # 清空上一輪累積的梯度
                with torch.enable_grad():   # 梯度追蹤
                    pr_decs = self.model(data_dict['input'])    # 前向傳播

                    #print("\n進入 Loss 前的 HM 數值範圍:")
                    #print("Min:", pr_decs['hm'].min().item())
                    #print("Max:", pr_decs['hm'].max().item())

                    loss, loss_stats = criterion(pr_decs, data_dict, epoch) # 損失計算 

        

                    loss.backward() # 反向傳播

                    self.optimizer.step()   # 梯度修改
            else:
                with torch.no_grad():   # 關閉梯度追蹤
                    
                    pr_decs = self.model(data_dict['input'])
                    loss, loss_stats = criterion(pr_decs, data_dict, epoch)

                    hm, wh, reg= pr_decs['hm'], pr_decs['wh'], pr_decs['reg']

                    torch.cuda.synchronize(self.device)
                    pred_pts2_no_score_and_center = self.decoder.ctdet_decode(hm, wh, reg, 
                                                                              include_center=False, 
                                                                              include_score=False, 
                                                                              return_Numpy=False) # get predict points
                    gt_pts2 = data_dict['pts_2'] # get ground truth points
                    
                    valid_class = val.validate(pred_pts2_no_score_and_center,
                                              gt_pts2,
                                              down_ratio=args.down_ratio,
                                              threshold_pixel=15,
                                              PCK_vert_level_strict=False)
                
                # valid metrics
                running_valid.mean_err_pts += valid_class.mean_err_pts
                running_valid.max_err_pts = max(valid_class.max_err_pts, running_valid.max_err_pts)
                running_valid.min_err_pts = min(valid_class.min_err_pts, running_valid.min_err_pts)
                running_valid.mre_pts += valid_class.mre_pts
                running_valid.mre_verts += valid_class.mre_verts
                running_valid.mean_err_verts += valid_class.mean_err_verts
                running_valid.pck_pts += valid_class.pck_pts
                running_valid.pck_verts += valid_class.pck_verts

                    
            # loss
            running_loss += loss.item()
            

            pbar.set_postfix({
                'Total loss': f"{loss.item():.4f}",
                'L_HM': f"{loss_stats['L_hm']:.4f}",
                'L_WH': f"{loss_stats['L_wh']:.4f}",
                'L_Off': f"{loss_stats['L_off']:.4f}",
                # 'L_Order': f"{loss_stats['L_order']:.4f}",
                # 'L_Space': f"{loss_stats['L_space']:.4f}",
                })
            
        # both train and val phase
        epoch_loss = running_loss / len(data_loader)
        print('{} loss: {}'.format(phase, epoch_loss))
    
        # only val phase
        if phase == "train":
            return epoch_loss
        elif phase == "val":
            running_valid.mean_err_pts /= len(data_loader)
            running_valid.mre_pts /= len(data_loader)
            running_valid.mre_verts /= len(data_loader)
            running_valid.mean_err_verts /= len(data_loader)
            running_valid.pck_pts /= (len(data_loader))
            running_valid.pck_verts /= (len(data_loader))

            print('=' * 40)
            print("Valid Summary:\n")
            print(" - Points Level: ")
            print(f"   Mean Error: {running_valid.mean_err_pts} pixels")
            print(f"   Max Error: {running_valid.max_err_pts} pixels")
            print(f"   Min Error: {running_valid.min_err_pts} pixels")
            print(f"   MRE: {running_valid.mre_pts} pixels")
            print(f"   PCK: {running_valid.pck_pts * 100 : 4f} % \n")
            print(" - Vertabrates Level: ")
            print(f"   Mean Error(pixels): {running_valid.mean_err_verts.tolist()}")
            print(f"   MRE(pixels): {running_valid.mre_verts.tolist()}")
            print(f"   PCK: {running_valid.pck_verts * 100 : 4f} % \n")

            epoch_valid = (
                            f"{running_valid.mean_err_pts : .6f} | "
                            f"{running_valid.max_err_pts : .6f} | "
                            f"{running_valid.min_err_pts : .6f} | "
                            f"{running_valid.mre_pts : .6f} | "
                            f"{running_valid.pck_pts : .6f} | "
                            f"{[round(x, 6) for x in running_valid.mean_err_verts.tolist()]} | "
                            f"{[round(x, 6) for x in running_valid.mre_verts.tolist()]} | "
                            f"{running_valid.pck_verts : 6f}\n"
                            )

            return epoch_loss, epoch_valid