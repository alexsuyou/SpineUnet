import matplotlib.pyplot as plt
import matplotlib.cm as cm
import numpy as np
import os

def load_log_data(filename):
    if not os.path.exists(filename):
        print(f"Error: Cannot find {filename}")
        return None
    
    epochs = []
    pts_mean_err = []
    pts_max_err = []
    pts_min_err = []
    pts_mre_err = []
    pts_pck = []

    verts_mean_err = []
    verts_mre_err = []
    verts_pck = []

    with open(filename, 'r', encoding='utf-8') as f:
        for line in f:
            if "Epoch:" not in line: # filter the first line
                continue

            try:
                parts = [p.strip() for p in line.split("|")]

                # get epoch num
                epoch_val = int(parts[0].replace("Epoch:", "").strip())
                epochs.append(epoch_val)

                # get pts_mean_err, pts_max_err, pts_min_err, pts_mre_err, pts_pck
                pts_mean_err.append(float(parts[1]))
                pts_max_err.append(float(parts[2]))
                pts_min_err.append(float(parts[3]))
                pts_mre_err.append(float(parts[4]))
                pts_pck.append(float(parts[5]))

                # get verts mean error
                v_mean_str = parts[6].strip('[]')
                v_mean_list = [float(mn.strip()) for mn in v_mean_str.split(',')]
                verts_mean_err.append(v_mean_list)
                
                # get verts mre error
                v_mre_str = parts[7].strip('[]')
                v_mre_list = [float(mn.strip()) for mn in v_mre_str.split(',')]
                verts_mre_err.append(v_mre_list)

                # get verts pck
                verts_pck.append(float(parts[8]))
            except (IndexError, ValueError) as e:
                raise(f"Format error, please check!!!(Error type: {e})")
        f.close()
    log_data = {
        "epochs": np.array(epochs),
        "pts_mean_err": np.array(pts_mean_err),
        "pts_max_err": np.array(pts_max_err),
        "pts_min_err": np.array(pts_min_err),
        "pts_mre_err": np.array(pts_mre_err),
        "pts_pck": np.array(pts_pck),
        "verts_mean_err": np.array(verts_mean_err),  
        "verts_mre_err": np.array(verts_mre_err),
        "verts_pck": np.array(verts_pck)
    }
    return log_data

class draw_val_metrics:
    def __init__(self, args):
        # Load data
        self.dataset = args.dataset
        self.weights_path = 'weights_'+ self.dataset
        self.model_folder = os.path.join(self.weights_path, args.data_dir)
        self.log_data = load_log_data(os.path.join(self.model_folder, 'val_metrics.txt'))

    # 繪製 pts 帶狀區間有色圖
    def draw_pts_mean_max_min_err_distribution(self):
        epochs = self.log_data['epochs']
        mean_err = self.log_data['pts_mean_err']
        max_err = self.log_data['pts_max_err']
        min_err = self.log_data['pts_min_err']

        plt.figure(figsize=(10, 6))

        # 1. 繪製 min 到 max 的誤差區間帶
        plt.fill_between(
            epochs,
            min_err,
            max_err,
            color='skyblue',
            alpha=0.3,
            label='Min-Max Range',
        )

        # 繪製 mean 平均誤差的主線
        plt.plot(epochs, mean_err, 'r-', linewidth=2, label='Mean Error (px)')

        # 將 Max 和 Min 的邊界線描出來
        plt.plot(epochs, max_err, 'b--', alpha=0.5, label='Max Error')
        plt.plot(epochs, min_err, 'g--', alpha=0.5, label='Min Error')

        plt.xlabel('Epochs', fontsize=12)
        plt.ylabel('Pixel Error (px)', fontsize=12)
        plt.title(
            'Spine Landmark Error Distribution (Mean, Min, Max)',
            fontsize=14,
            fontweight='bold',
        )
        plt.legend(loc='upper right')
        plt.grid(True, linestyle='--', alpha=0.6)

        plt.tight_layout()
        plt.show()

    # 繪製 pts mean max min error 的折線圖
    def draw_pts_mean_max_min_err_lines(self):

        epochs = self.log_data['epochs']
        mean_err = self.log_data['pts_mean_err']
        max_err = self.log_data['pts_max_err']
        min_err = self.log_data['pts_min_err']
        
        plt.figure(figsize=(10, 6))

        plt.plot(epochs, mean_err, 'r-', linewidth=2, label="Mean Error")
        plt.plot(epochs, max_err, 'b-', linewidth=2, label="Max Error")
        plt.plot(epochs, min_err, 'g-', linewidth=2, label="Min Error")

        plt.xlabel('Epochs', fontsize=12)
        plt.ylabel('Pixel Error (px)', fontsize=12)
        plt.title(
            "Single Points Error Trends",
            fontsize=14,
            fontweight='bold')
        plt.legend(loc='upper right')
        plt.grid(True, linestyle='--', alpha=0.6)

        plt.tight_layout()
        plt.show()

    # 繪製 verts mean max min error 的折線圖
    def draw_verts_mean_err(self):
        epochs = self.log_data['epochs']
        verts_mean_err = self.log_data['verts_mean_err'] # Shape: [epoch, 17]

        if verts_mean_err.size == 0:
            raise("Error: Cannot found 17 vertebrates mean error figure")

        plt.figure(figsize=(12, 7))

        colors = cm.rainbow(np.linspace(0, 1, 17))

        for i in range(17):
            plt.plot(
                epochs, 
                verts_mean_err[:, i], 
                color=colors[i], 
                linewidth=1.5, 
                alpha=0.8, 
                label=f'Vert {i+1}'
            )

        plt.xlabel('Epochs', fontsize=12)
        plt.ylabel('Mean Error (px)', fontsize=12)
        plt.title('17 Vertebrate Mean Error Trends', fontsize=14, fontweight='bold')

   
        legend = plt.legend(
            bbox_to_anchor=(1.05, 1),
            loc='upper left',
        )
        for handle in legend.legend_handles:
            handle.set_linewidth(3)
        
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.show()

    # 繪製 pts mre 的折線圖
    def draw_pts_mre_err(self):
    
        epochs = self.log_data['epochs']
        pts_mre_err = self.log_data['pts_mre_err']
        
        plt.figure(figsize=(10, 6))

        plt.plot(epochs, pts_mre_err, 'b-', linewidth=2, label="Mean Error")

        plt.xlabel('Epochs', fontsize=12)
        plt.ylabel('MRE (px)', fontsize=12)
        plt.title(
            "Single Points Mean Relative Error (MRE) Trends",
            fontsize=14,
            fontweight='bold')
        plt.legend(loc='upper right')
        plt.grid(True, linestyle='--', alpha=0.6)

        plt.tight_layout()
        plt.show()

    # 繪製 verts mre 的折線圖
    def draw_verts_mre_err(self):
            epochs = self.log_data['epochs']
            verts_mre_error = self.log_data['verts_mre_err'] # Shape: [epoch, 17]
    
            if verts_mre_error.size == 0:
                raise("Error: Cannot found 17 vertebrates mre error figure")
    
            plt.figure(figsize=(12, 7))
    
            colors = cm.rainbow(np.linspace(0, 1, 17))
    
            for i in range(17):
                plt.plot(
                    epochs, 
                    verts_mre_error[:, i], 
                    color=colors[i], 
                    linewidth=1.5, 
                    alpha=0.8, 
                    label=f'Vert {i+1}'
                )
    
            plt.xlabel('Epochs', fontsize=12)
            plt.ylabel('Mean Error (px)', fontsize=12)
            plt.title('17 Vertebrate Mean Relative Error (MRE) Trend', fontsize=14, fontweight='bold')
    
       
            legend = plt.legend(
                bbox_to_anchor=(1.05, 1),
                loc='upper left',
            )
            for handle in legend.legend_handles:
                handle.set_linewidth(3)
            
            plt.grid(True, linestyle='--', alpha=0.6)
            plt.tight_layout()
            plt.show()
    def draw_pck(self):
        epochs = self.log_data['epochs']
        pts_pck = self.log_data['pts_pck'] * 100
        verts_pck = self.log_data['verts_pck'] * 100
        
        plt.figure(figsize=(10, 6))

        plt.plot(epochs, pts_pck, 'bo-', linewidth=2, label="Points PCK")
        plt.plot(epochs, verts_pck, 'go-', linewidth=2, label="Verts PCK")

        plt.xlabel('Epochs', fontsize=12)
        plt.ylabel('PCK Accuracy (%)', fontsize=12)
        plt.title(
            "Both Single Points and 17 vertebrates Percentage of Correct Keypoints (PCk) Trends",
            fontsize=14,
            fontweight='bold')
        plt.legend(loc='upper left')
        plt.grid(True, linestyle='--', alpha=0.6)

        plt.tight_layout()
        plt.show()