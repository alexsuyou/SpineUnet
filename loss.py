import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class RegL1Loss(nn.Module):
    def __init__(self, num_classes):
        super(RegL1Loss, self).__init__()
        self.num_classes = num_classes # the channel num

    def _gather_feat(self, feat, ind, mask=None):
        dim = feat.size(2)
        ind = ind.unsqueeze(2).expand(ind.size(0), ind.size(1), dim)
        feat = feat.gather(1, ind)
        if mask is not None:
            mask = mask.unsqueeze(2).expand_as(feat)
            feat = feat[mask]
            feat = feat.view(-1, dim)
        return feat

    def _tranpose_and_gather_feat(self, feat, ind):
        feat = feat.permute(0, 2, 3, 1).contiguous()
        feat = feat.view(feat.size(0), -1, feat.size(3))
        feat = self._gather_feat(feat, ind)
        return feat

    def forward(self, output, mask, ind, target):
        pred = self._tranpose_and_gather_feat(output, ind)

        # for multichannel (eg. channel num k = 17)
        if self.num_classes > 1:
            b, k, _ = pred.shape

            # for wh head
            # Reshape [b, k, 136] into a [b, k, k, 8] matrix grid, and use torch.diagonal to extract only the diagonal elements
            # This filters out the 128 zero-padded invalid channels to prevent gradient dilution.
            if pred.shape[-1] == self.num_classes * 8:
                pred = torch.diagonal(pred.view(b, k, k, 8), dim1=1, dim2=2).permute(0, 2, 1) 
                target = torch.diagonal(target.view(b, k, k, 8), dim1=1, dim2=2).permute(0, 2, 1)
                if mask.shape[-1] == self.num_classes * 8:
                    mask = torch.diagonal(mask.view(b, k, k, 8), dim1=1, dim2=2).permute(0, 2, 1)

            # for reg head (eg. num_class = 17, has 17 * 2 = 34)
            # same function as wh
            elif pred.shape[-1] == self.num_classes * 2:
                pred = torch.diagonal(pred.view(b, k, k, 2), dim1=1, dim2=2).permute(0, 2, 1)
                target = torch.diagonal(target.view(b, k, k, 2), dim1=1, dim2=2).permute(0, 2, 1)
                if mask.shape[-1] == self.num_classes * 2:
                    mask = torch.diagonal(mask.view(b, k, k, 2), dim1=1, dim2=2).permute(0, 2, 1)
        
        mask = mask.unsqueeze(2).expand_as(pred).float()
        
        loss = F.l1_loss(pred * mask, target * mask, reduction='sum')
        loss = loss / (mask.sum() + 1e-4)
        return loss

class FocalLoss(nn.Module):
  def __init__(self):
    super(FocalLoss, self).__init__()

  def forward(self, pred, gt):
      # pred = torch.clamp(pred, min=1e-4, max=1.0 - 1e-4)
      pos_inds = gt.eq(1).float()
      neg_inds = gt.lt(1).float()
      neg_weights = torch.pow(1 - gt, 4)

      loss = 0

      # add epsilon in case explosion
      pos_loss = torch.log(pred + 1e-6) * torch.pow(1 - pred, 2) * pos_inds
      neg_loss = torch.log(1 - pred + 1e-6) * torch.pow(pred, 2) * neg_weights * neg_inds

      num_pos  = pos_inds.float().sum()
      pos_loss = pos_loss.sum()
      neg_loss = neg_loss.sum()

      if num_pos == 0:
        loss = loss - neg_loss
      else:
        loss = loss - (pos_loss + neg_loss) / num_pos
      return loss

class SpinalConstrainLoss(nn.Module):
    def __init__(self, num_classes,tolerance_ratio): # Tolerance ratio for the distance between consecutive ground truth vertebral centers
        super(SpinalConstrainLoss, self).__init__()
        self.num_classes = num_classes
        self.tolerance_ratio = tolerance_ratio
    
    def _soft_argmax(self, heat):
        batch, c, h, w = heat.size()
        heat = heat.view(batch, c, -1) # shape: [batch, c, h, w] -> [batch, c, h * w]
        heat = F.softmax(heat * 10, dim=-1) # change num into softmax probability
        heat = heat.view(batch, c, h, w) # shape: [batch, c, h * w] -> [batch, c, h, w]

        device = heat.device
        # build a 2D grid and get the x, y coordinate for all points
        yy, xx = torch.meshgrid(
            torch.arange(h, device=device, dtype=torch.float32),
            torch.arange(w, device=device, dtype=torch.float32),
            indexing="ij"
        ) # shape: [h, w]
        pred_x = torch.sum(heat * xx.unsqueeze(0).unsqueeze(0), dim=(-2, -1)) # shape: [b, c]
        pred_y = torch.sum(heat * yy.unsqueeze(0).unsqueeze(0), dim=(-2, -1)) # shape: [b, c]

        return torch.stack([pred_x, pred_y], dim=-1) # shape: [b, c, 2], 0 is x and 1 is y


    
    def forward(self, pred, gt):
        device = pred.device
        gt = gt.to(device)

        order_loss = torch.tensor(0.0, device=device) # accumulate the loss for the order of the spine
        spacing_loss = torch.tensor(0.0, device=device) # accumulate the loss for the physiological spacing

        #if self.num_classes <= 1: # skip spinal Constrain Loss if num_classes is 1
        #    return order_loss, spacing_loss

        # get pred center coordinate
        pred_centers = self._soft_argmax(pred)

        # get ground truth center coordinate
        gt_centers = []
        for i in range(self.num_classes):
            gt_coords = gt[:, i * 4 : i * 4 + 4, :]
            gt_center_coord = torch.mean(gt_coords, dim=1) # shape: [b, c * 4, 2] -> [b, 2]
            gt_centers.append(gt_center_coord)
        gt_centers = torch.stack(gt_centers, dim=1) # shape: [b, 2] -> [b, c, 2]
        
        pred_ys = pred_centers[:, :, 1]

        for i in range(self.num_classes - 1):
            # ordering loss
            diff = pred_ys[:, i] - pred_ys[:, i + 1]
            order_loss += torch.mean(torch.relu(diff))

            # spacing loss
            pred_dist = pred_centers[:, i + 1, :] - pred_centers[:, i, :]
            pred_dist = torch.norm(pred_dist, p=2, dim=-1)
            gt_dist = gt_centers[:, i + 1, :] - gt_centers[:, i, :]
            gt_dist = torch.norm(gt_dist, p=2, dim=-1)

            dynamic_min_d = gt_dist * (1 - self.tolerance_ratio)
            dynamic_max_d = gt_dist * (1 + self.tolerance_ratio)

            too_close = torch.relu(dynamic_min_d - pred_dist)
            too_far = torch.relu(pred_dist - dynamic_max_d)

            spacing_loss += torch.mean(too_close + too_far)
              
        return order_loss, spacing_loss


class LossAll(torch.nn.Module):
    def __init__(self, num_classes):
        super(LossAll, self).__init__()
        self.L_hm = FocalLoss()
        self.L_off = RegL1Loss(num_classes)
        self.L_wh = RegL1Loss(num_classes)
        self.L_geo = SpinalConstrainLoss(num_classes, tolerance_ratio=0.1)


    def get_ramp_weight(
        self,
        step,
        ramp_steps,
        max_weight: float = 0.1,
        min_weight: float = 0.05,
        mode: str = "linear",
    ):
        if ramp_steps <= 0:
            return max_weight

        progress = min(1.0, max(0.0, step - 10 / ramp_steps)) 

        if mode == "cosine":
            progress = 0.5 * (1.0 - math.cos(math.pi * progress))
        elif mode != "linear":
            raise ValueError(f"Unsupported ramp mode: {mode}")

        return min_weight + (max_weight - min_weight) * progress


            

    def forward(self, pr_decs, gt_batch, epoch):

        self.W_hm = 1
        self.W_Wh = 1
        self.W_off = 1

        #self.W_order = 1
        #self.W_space = 1
        
        L_hm  = self.L_hm(pr_decs['hm'],  gt_batch['hm'])
        L_wh  = self.L_wh(pr_decs['wh'], gt_batch['reg_mask'], gt_batch['ind'], gt_batch['wh'])
        L_off = self.L_off(pr_decs['reg'], gt_batch['reg_mask'], gt_batch['ind'], gt_batch['reg'])
        loss_dec = L_hm * self.W_hm + L_wh * self.W_wh + L_off * self.W_off
        
        # L_order, L_space = self.L_geo(pr_decs['hm'], gt_batch["pts_2"])
        # loss_dec = L_hm * self.W_hm + L_wh * self.W_wh + L_off * self.W_off + L_order * self.W_order + L_space * self.W_space

        
        loss_stats = {
           'L_hm': L_hm,
           'L_wh': L_wh,
           'L_off': L_off,
           # 'L_order': L_order,
           # 'L_space': L_space,
        }
        
        return loss_dec, loss_stats
