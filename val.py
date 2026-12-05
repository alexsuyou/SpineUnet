import torch
import torch.nn as nn
import torch.nn.functional as F
import decoder
from dataclasses import dataclass

@dataclass
class VAL_CLASS:
    mean_err_pts: float = 0.
    max_err_pts: float = float("-inf")
    min_err_pts: float = float("inf")
    mre_pts: float = 0.
    mre_verts: torch.Tensor = torch.zeros(17)
    mean_err_verts: torch.Tensor = torch.zeros(17)
    pck_pts: float = 0.
    pck_verts: float = 0.

    def to(self, device):
        self.mre_verts = self.mre_verts.to(device)
        self.mean_err_verts = self.mean_err_verts.to(device)
        return self


# 平均相對誤差 (Mean Relative Error, MRE)
def MRE(pred_pts, ground_pts):

    # MRE = 1/N * SUM(||pred_i - gt_i|| / ||gt_i||)

    # ||pred_i - gt_i||
    distance, *_ = error_pts(pred_pts, ground_pts)
    # mean_pixel_error = distance.mean().item

    # ||gt_i||
    gt_norm = torch.norm(ground_pts, p=2, dim=-1)

    # ||pred_i - gt_i|| / ||gt_i||
    relative_error = distance / (gt_norm + 1e-6)

    # MRE for points
    mre_pts = relative_error.mean().item() # float
    # MRE for each vertabrate
    mre_verts = relative_error.reshape([-1, 17, 4]).mean(dim=0).mean(dim=-1) # shape: [17]
    return mre_pts, mre_verts

# 單一個點的各種誤差
def error_pts(pred_pts, ground_pts):
    distance = F.pairwise_distance(pred_pts, ground_pts, p=2) # shape: [1, 68]
    mean_error = distance.mean() # float
    max_error = distance.max() # float
    min_error = distance.min() # float
    return distance, mean_error, max_error, min_error

# 每個脊椎的平均誤差
def error_verts(pred_pts, ground_pts):
    distance = F.pairwise_distance(pred_pts, ground_pts, p=2) # shape: [1, 68]
    mean_error = distance.reshape([-1, 17, 4]).mean(dim=2).squeeze(0) # shape: [17]
    return mean_error

# 正確關鍵點百分比（Percentage of Correct Keypoints, PCK）

# Points level PCK
def PCK_pts_level(pred_pts, ground_pts, threshold_pixel=5.0):
    # PCK = points in threshold / total points
    distance, *_ = error_pts(pred_pts, ground_pts) # shape: [1, 68]
    correct_count = (distance <= threshold_pixel).sum().item()

    # Total Points
    total_count = distance.numel()

    # Count PCK
    pck = correct_count / total_count
    return pck

# Vertabrate level PCK
def PCK_vert_level(pred_pts, ground_pts, threshold_pixel=5.0, is_stricts=False):
    
    # Stricts Vertabrate level PCK
    # correct pts in each vert = number of points <= threshold_pixel 
    # PCK = correct pts in each vert / total verts
    
    # Non stricts Vertabrate level PCK
    # correct_vert = mean distance in each vertabrate <= threshold_pixel
    # PCK = correct_vert / total verts
    
    if is_stricts:
        distance, *_ = error_pts(pred_pts, ground_pts) # shape: [1, 68]
        distance_reshape = distance.reshape([-1, 17, 4]) # shape: [17, 4]
        correct_pts_in_vert_count = (distance_reshape <= threshold_pixel).sum(dim=1) # shape: [17]
        correct_vert_count = (correct_pts_in_vert_count == 4).sum().item()
    else:
        mean_error_vert = error_verts(pred_pts, ground_pts) # shape: [17]
        correct_vert_count = (mean_error_vert <= threshold_pixel).sum().item()

    # Total Points
    total_vert_count = (pred_pts.shape[0] * 17)

    # Count PCK
    pck = correct_vert_count / total_vert_count

    return pck

def validate(pred_points, ground_points, down_ratio, threshold_pixel=5, PCK_vert_level_strict=False):

    device = pred_points.device
    ground_points = ground_points.to(device)
    #print(f"pred:{pred_points} ground:{ground_points}")
    
    
    # get prdiction points and ground truth points
    pd_pts2 = pred_points # 資料格式為 [[tl, tr, bl, br], ...], shape: [17, 8]
    pd_pts2_reshaped = torch.reshape(pd_pts2, [1, 68, 2]) # 資料格式為 [[[tl], [tr], [bl], [br]...]], shape: [1, 68, 2]
    gt_pts2 = ground_points # 從 processing_train 中傳入 pts，資料格式為 [[[tl], [tr], [bl], [br]...]], shape: [1, 68, 2]
    
    dist_pts, mean_error_pts, max_error_pts, min_error_pts = error_pts(pd_pts2_reshaped, gt_pts2)
    mre_pts, mre_verts = MRE(pd_pts2_reshaped, gt_pts2)
    mean_error_verts = error_verts(pd_pts2_reshaped, gt_pts2)
    pck_pts_level = PCK_pts_level(pd_pts2_reshaped, gt_pts2, threshold_pixel)
    pck_verts_level = PCK_vert_level(pd_pts2_reshaped, gt_pts2, threshold_pixel, PCK_vert_level_strict)

    valid = VAL_CLASS(
        mean_err_pts=mean_error_pts.item(), # float
        max_err_pts= max_error_pts.item(), # float
        min_err_pts=min_error_pts.item(), # float
        mre_pts=mre_pts, # float
        mre_verts=mre_verts, # Tensor, shape: [17]
        mean_err_verts=mean_error_verts, # Tensor, shape: [17]
        pck_pts=pck_pts_level, # float
        pck_verts=pck_verts_level # float
    ).to(device=device)
    '''
    valid_dict = {
        "MEAN_ERROR_POINTS": mean_error_pts, # float
        "MAX_ERROR_POINTS": max_error_pts, # float
        "MIN_ERROR_POINTS": min_error_pts, # float
        "MRE_POINTS": mre_pts, # float
        "MRE_VERTABRATES": mre_verts, # Tensor, shape: [17]
        "MEAN_ERROR_VERTABRATES": mean_error_verts, # Tensor, shape: [17]
        "PCK_POINTS_LEVEL": pck_pts_level, # float
        "PCK_VERTABRATES_LEVEL": pck_verts_level # float
    }
    ''' 

    return valid


