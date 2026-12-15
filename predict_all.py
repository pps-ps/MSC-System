import os
import glob
import cv2
import torch
import numpy as np
import albumentations as A
from albumentations.pytorch import ToTensorV2
from ultralytics import YOLO
from src.model import KneePoseModel

# ================= ⚙️ 路径配置 =================
PROJECT_ROOT = r"C:\Users\Administrator\Desktop\pose_project"
YOLO_PATH = os.path.join(PROJECT_ROOT, "11nbest.pt")
HRNET_PATH = os.path.join(PROJECT_ROOT, "newbest_model.pth")
INPUT_FOLDER = os.path.join(PROJECT_ROOT, "predict")
OUTPUT_FOLDER = os.path.join(INPUT_FOLDER, "results_with_scale")
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
IMG_SIZE = (1024, 1024)

# ================= 📐 几何计算核心 =================
class GeometryCalculator:
    def __init__(self, points, side_key, pixel_spacing=1.0):
        self.pts = points
        self.side_key = side_key  
        self.spacing = pixel_spacing 
        self.vp = {} 
        
        # 严格定义：Knee_Top 为 3 和 4 的中点，Ankle 为 8 和 9 的中点
        self.vp['Knee_Top'] = self.midpoint(3, 4)
        self.vp['Knee_Bot'] = self.midpoint(5, 6)
        self.vp['Ankle'] = self.midpoint(8, 9)

    def midpoint(self, idx1, idx2):
        if idx1 in self.pts and idx2 in self.pts:
            return (np.array(self.pts[idx1]) + np.array(self.pts[idx2])) / 2
        return None

    def get_vector(self, pt_start, pt_end):
        return np.array(pt_end) - np.array(pt_start)

    def calculate_angle(self, vec1, vec2):
        if vec1 is None or vec2 is None: return None
        if np.linalg.norm(vec1) == 0 or np.linalg.norm(vec2) == 0: return None
        u1 = vec1 / np.linalg.norm(vec1)
        u2 = vec2 / np.linalg.norm(vec2)
        dot = np.clip(np.dot(u1, u2), -1.0, 1.0)
        return np.degrees(np.arccos(dot))

    def get_medial_lateral(self, p_a, p_b):
        if p_a is None or p_b is None: return None, None
        left_pt = p_a if p_a[0] < p_b[0] else p_b
        right_pt = p_b if p_a[0] < p_b[0] else p_a

        if self.side_key == 'Leg_Image_Left':
            return right_pt, left_pt 
        else:
            return left_pt, right_pt 

    def is_varus(self, pt_top, pt_mid, pt_bot):
        if any(x is None for x in [pt_top, pt_mid, pt_bot]): return False
        dy = pt_bot[1] - pt_top[1]
        if dy == 0: return False
        
        line_x = pt_top[0] + (pt_mid[1] - pt_top[1]) * (pt_bot[0] - pt_top[0]) / dy
        delta_x = pt_mid[0] - line_x 

        if self.side_key == 'Leg_Image_Left':
            return delta_x < 0
        else:
            return delta_x > 0

    def calculate_mad(self):
        p1 = self.pts.get(0)
        p_ankle = self.vp.get('Ankle')
        # MAD 强制使用 Knee_Top 作为偏离度的中间参照点
        p_knee = self.vp.get('Knee_Top')
        if any(x is None for x in [p1, p_ankle, p_knee]): return None, None
        
        p1_arr, p_ankle_arr, p_knee_arr = np.array(p1), np.array(p_ankle), np.array(p_knee)
        vec_line = p_ankle_arr - p1_arr
        vec_point = p_knee_arr - p1_arr
        cross_prod = np.cross(vec_line, vec_point)
        dist_px = abs(cross_prod) / np.linalg.norm(vec_line)
        
        varus_status = self.is_varus(p1, p_knee, p_ankle)
        mad_dir = "Medial (Varus)" if varus_status else "Lateral (Valgus)"
        
        # 乘以像素系数，转化为实际物理距离
        return dist_px * self.spacing, mad_dir

    def execute_analysis(self):
        p, vp = self.pts, self.vp
        res = {}
        
        m_prox, l_prox = self.get_medial_lateral(p.get(0), p.get(1))
        m_fem, l_fem = self.get_medial_lateral(p.get(3), p.get(4))
        m_tib, l_tib = self.get_medial_lateral(p.get(5), p.get(6))
        m_ank, l_ank = self.get_medial_lateral(p.get(8), p.get(9))

        hip = p.get(0)
        knee_top = vp.get('Knee_Top')
        knee_bot = vp.get('Knee_Bot')
        ankle = vp.get('Ankle')

        if hip is not None and knee_top is not None and l_fem is not None:
            res['mLDFA'] = self.calculate_angle(self.get_vector(knee_top, hip), self.get_vector(knee_top, l_fem))

        if ankle is not None and knee_bot is not None and m_tib is not None:
            res['mMPTA'] = self.calculate_angle(self.get_vector(knee_bot, ankle), self.get_vector(knee_bot, m_tib))

        if ankle is not None and knee_bot is not None and l_ank is not None:
            res['mLDTA'] = self.calculate_angle(self.get_vector(ankle, knee_bot), self.get_vector(ankle, l_ank))
            
        if hip is not None and knee_top is not None and l_prox is not None:
            res['LPFA'] = self.calculate_angle(self.get_vector(hip, knee_top), self.get_vector(hip, l_prox))

        if m_fem is not None and l_fem is not None and m_tib is not None and l_tib is not None:
            res['JLCA'] = self.calculate_angle(self.get_vector(m_fem, l_fem), self.get_vector(m_tib, l_tib))

        # AMA 强制使用 Knee_Top
        if hip is not None and knee_top is not None and 2 in p:
            res['AMA'] = self.calculate_angle(self.get_vector(knee_top, hip), self.get_vector(knee_top, p[2]))

        if hip is not None and knee_bot is not None and ankle is not None:
            v_f, v_t = self.get_vector(knee_bot, hip), self.get_vector(knee_bot, ankle)
            raw_angle = self.calculate_angle(v_f, v_t)
            if raw_angle is not None:
                res['HKA'] = abs(180.0 - raw_angle)
                res['HKA_DIR'] = "Varus" if self.is_varus(hip, knee_bot, ankle) else "Valgus"

        if 2 in p and 7 in p and knee_top is not None and knee_bot is not None:
            dev_angle = 180 - self.calculate_angle(self.get_vector(knee_top, p[2]), self.get_vector(knee_bot, p[7]))
            if dev_angle is not None:
                res['FTA'] = 180 + dev_angle if self.is_varus(p[2], knee_bot, p[7]) else 180 - dev_angle  

        # MAD 逻辑已在内部使用了 Knee_Top 和 spacing 乘数
        mad_val, mad_dir = self.calculate_mad()
        if mad_val is not None: 
            res['MAD'] = mad_val
            res['MAD_DIR'] = mad_dir

        # ================= 新增：计算腿长 (Leg_Length) =================
        # 0点 (hip) 到 8和9的中点 (ankle) 的距离，并乘以比例系数
        if hip is not None and ankle is not None:
            leg_len_px = np.linalg.norm(np.array(hip) - np.array(ankle))
            res['Leg_Length'] = leg_len_px * self.spacing

        return res

    def draw_on_image(self, img, metrics):
        def pt(p): return (int(p[0]), int(p[1]))
        
        C_MECH, C_ANAT, C_JOINT, C_MAD, C_TEXT  = (255, 255, 0), (255, 0, 255), (0, 255, 0), (0, 165, 255), (0, 255, 255)
        line_thick, mad_thick, scale, thick = 8, 4, 1.2, 3
        font = cv2.FONT_HERSHEY_SIMPLEX
        
        p, vp = self.pts, self.vp
        
        if 0 in p and vp['Knee_Top'] is not None: cv2.line(img, pt(p[0]), pt(vp['Knee_Top']), C_MECH, line_thick)
        if vp['Knee_Bot'] is not None and vp['Ankle'] is not None: cv2.line(img, pt(vp['Knee_Bot']), pt(vp['Ankle']), C_MECH, line_thick)
        if 2 in p and vp['Knee_Top'] is not None: cv2.line(img, pt(p[2]), pt(vp['Knee_Top']), C_ANAT, line_thick)
        if 7 in p and vp['Knee_Bot'] is not None: cv2.line(img, pt(p[7]), pt(vp['Knee_Bot']), C_ANAT, line_thick)
        if 0 in p and 1 in p: cv2.line(img, pt(p[0]), pt(p[1]), C_JOINT, line_thick)
        if 3 in p and 4 in p: cv2.line(img, pt(p[3]), pt(p[4]), C_JOINT, line_thick)
        if 5 in p and 6 in p: cv2.line(img, pt(p[5]), pt(p[6]), C_JOINT, line_thick)
        if 8 in p and 9 in p: cv2.line(img, pt(p[8]), pt(p[9]), C_JOINT, line_thick)
        if 0 in p and vp['Ankle'] is not None: cv2.line(img, pt(p[0]), pt(vp['Ankle']), C_MAD, mad_thick)
        
        def put_label(text, pos, offset=(20, 0)):
            x, y = int(pos[0]) + offset[0], int(pos[1]) + offset[1]
            cv2.putText(img, text, (x, y), font, scale, (0,0,0), thick+2)
            cv2.putText(img, text, (x, y), font, scale, C_TEXT, thick)

        if metrics.get('LPFA') is not None and 0 in p: 
            put_label(f"LPFA:{metrics['LPFA']:.1f}", p[0], offset=(50, 20))

        if vp['Knee_Top'] is not None:
            if metrics.get('HKA') is not None:
                val = metrics['HKA']
                dir_str = metrics.get('HKA_DIR', '')
                col = (0, 0, 255) if val > 3 else (0, 255, 0) 
                loc = pt(vp['Knee_Top'] + np.array([-240, 0])) 
                cv2.putText(img, f"HKA:{val:.1f} {dir_str}", loc, font, 1.5, (0,0,0), 6) 
                cv2.putText(img, f"HKA:{val:.1f} {dir_str}", loc, font, 1.5, col, 3)     
            
            if metrics.get('mLDFA') is not None: 
                put_label(f"mLDFA:{metrics['mLDFA']:.1f}", vp['Knee_Top'], offset=(70, -50))
            if metrics.get('AMA') is not None and 2 in p:
                put_label(f"AMA:{metrics['AMA']:.1f}", (np.array(p[2]) + np.array(vp['Knee_Top'])) / 2, offset=(40, 0))
            
            # 修正：将 MAD 的文本标签移到 Knee_Top 进行渲染，因为其计算点已被强制设定为 Knee_Top
            if metrics.get('MAD') is not None:
                unit = "mm" if self.spacing != 1.0 else "px"
                put_label(f"MAD:{metrics['MAD']:.1f} {unit} {metrics['MAD_DIR']}", vp['Knee_Top'], offset=(-300, 70))

        if vp['Knee_Bot'] is not None:
            if metrics.get('mMPTA') is not None: 
                put_label(f"mMPTA:{metrics['mMPTA']:.1f}", vp['Knee_Bot'], offset=(70, 50))
            if metrics.get('JLCA') is not None: 
                put_label(f"JLCA:{metrics['JLCA']:.1f}", vp['Knee_Bot'], offset=(-180, 0))
            if metrics.get('FTA') is not None and 7 in p:
                put_label(f"FTA:{metrics['FTA']:.1f}", (np.array(p[7]) + np.array(vp['Knee_Bot'])) / 2, offset=(40, 0))

        if vp['Ankle'] is not None:
            if metrics.get('mLDTA') is not None:
                put_label(f"mLDTA:{metrics['mLDTA']:.1f}", vp['Ankle'], offset=(50, 0))
            # 新增：把腿长的计算结果绘制在图像的 Ankle 附近
            if metrics.get('Leg_Length') is not None:
                unit = "mm" if self.spacing != 1.0 else "px"
                put_label(f"Leg Length:{metrics['Leg_Length']:.1f} {unit}", vp['Ankle'], offset=(-350, 50))

# ================= 🏭 主流水线 =================
class OrthoPipeline:
    def __init__(self):
        print(f"🚀 初始化... Device: {DEVICE}")
        self.yolo = YOLO(YOLO_PATH)
        
        self.hrnet = KneePoseModel(num_kpts=10)
        state = torch.load(HRNET_PATH, map_location=DEVICE)
        self.hrnet.load_state_dict({k.replace("module.", ""): v for k, v in state.items()})
        self.hrnet.to(DEVICE).eval()
        
        self.transform = A.Compose([
            A.LongestMaxSize(max_size=IMG_SIZE[0]),
            A.PadIfNeeded(min_height=IMG_SIZE[0], min_width=IMG_SIZE[1], border_mode=cv2.BORDER_CONSTANT),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2()
        ])

    def detect_scale_box_exact(self, img_bgr, physical_length_mm=100.0):
        img_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        H, W = img_gray.shape

        x_start, x_end = int(W * 0.92), W - 5  
        y_start, y_end = int(H * 0.425), int(H * 0.575)
        
        if y_end <= y_start or x_end <= x_start: return 1.0, None

        roi = img_gray[y_start:y_end, x_start:x_end]
        _, binary = cv2.threshold(roi, 150, 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_h, best_rect, best_cnt = 0, None, None
        roi_height = y_end - y_start

        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if h > 20 and h < roi_height * 0.95 and h > best_h:
                best_h, best_rect, best_cnt = h, (x, y, w, h), cnt

        if best_rect is not None:
            rx, ry, rw, rh = best_rect
            global_cnt = best_cnt.copy()
            global_cnt[:, 0, 0] += x_start
            global_cnt[:, 0, 1] += y_start
            return physical_length_mm / rh, {
                'closed_mask': closed, 
                'x_start': x_start, 'y_start': y_start, 'x_end': x_end, 'y_end': y_end,
                'gx': rx + x_start, 'gy': ry + y_start, 'gw': rw, 'gh': rh, 'cnt': global_cnt
            }
        return 1.0, None

    def map_coords_back(self, point, box):
        px, py = point
        x1, y1, w, h = box
        scale = IMG_SIZE[0] / max(w, h)
        return int((px - (IMG_SIZE[0] - w * scale) / 2) / scale + x1), int((py - (IMG_SIZE[1] - h * scale) / 2) / scale + y1)

    def process_folder(self):
        extensions = ["*.jpg", "*.png", "*.bmp", "*.jpeg"]
        img_files = []
        for ext in extensions:
            img_files.extend(glob.glob(os.path.join(INPUT_FOLDER, ext)))
            img_files.extend(glob.glob(os.path.join(INPUT_FOLDER, ext.upper())))
        
        img_files = list(set(img_files))
        
        print(f"📂 发现 {len(img_files)} 张图片，开始分析...")
        for img_path in img_files:
            print(f"\nProcessing: {os.path.basename(img_path)}")
            self.run_single_image(img_path)

    def run_single_image(self, img_path):
        img_bgr = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img_bgr is None: return
        
        vis_img = img_bgr.copy()
        height, width, _ = img_bgr.shape
        base_name_lower = os.path.basename(img_path).lower()

        scale_mm_per_px, scale_info = self.detect_scale_box_exact(img_bgr, physical_length_mm=100.0)
        if scale_info is not None:
            print(f"   🔍 成功找到刻度尺！比例为: {scale_mm_per_px:.4f} mm/px")
            xs, ys, xe, ye = scale_info['x_start'], scale_info['y_start'], scale_info['x_end'], scale_info['y_end']
            gx, gy, gw, gh = scale_info['gx'], scale_info['gy'], scale_info['gw'], scale_info['gh']
            cv2.rectangle(vis_img, (xs, ys), (xe, ye), (0, 0, 255), 2)
            cv2.putText(vis_img, "ROI (15%)", (xs - 120, ys - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            
            pip_h, pip_w = scale_info['closed_mask'].shape
            vis_img[0:pip_h, 0:pip_w] = cv2.cvtColor(scale_info['closed_mask'], cv2.COLOR_GRAY2BGR)
            cv2.rectangle(vis_img, (0, 0), (pip_w, pip_h), (255, 255, 0), 3)
            
            cv2.drawContours(vis_img, [scale_info['cnt']], -1, (255, 0, 0), 2)
            cv2.rectangle(vis_img, (gx, gy), (gx + gw, gy + gh), (0, 255, 0), 2)
            cv2.putText(vis_img, f"H:{gh}px -> {scale_mm_per_px:.4f} mm/px", (gx - 450, gy + gh // 2), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

        results = self.yolo(img_bgr, verbose=False)
        boxes_info = []
        
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                cls_name = self.yolo.names[int(box.cls[0])].lower()
                cx = (x1 + x2) / 2
                boxes_info.append({'cx': cx, 'coords': (x1, y1, x2, y2), 'cls': cls_name})
                
        if not boxes_info:
            print("   ⚠️ YOLO未检测到任何关节框。")
            return

        legs_list = []
        if len(boxes_info) <= 4:
            print(f"   🤖 框数判定 ({len(boxes_info)}个框): 明确为【单腿】。")
            legs_list.append(boxes_info)
        else:
            print(f"   🤖 框数判定 ({len(boxes_info)}个框): 明确为【双腿】，开始切分...")
            boxes_info.sort(key=lambda b: b['cx'])
            max_gap = 0
            split_idx = 0
            
            for i in range(1, len(boxes_info)):
                gap = boxes_info[i]['cx'] - boxes_info[i-1]['cx']
                if gap > max_gap:
                    max_gap = gap
                    split_idx = i
            
            legs_list.append(boxes_info[:split_idx])  
            legs_list.append(boxes_info[split_idx:])  

        for i, leg_boxes in enumerate(legs_list):
            if not leg_boxes: continue
            
            avg_cx = sum(b['cx'] for b in leg_boxes) / len(leg_boxes)
            side_key = None
            
            if any(k in base_name_lower for k in ['_l', 'left', 'zuo']):
                side_key = 'Leg_Image_Left'
            elif any(k in base_name_lower for k in ['_r', 'right', 'you']):
                side_key = 'Leg_Image_Right'
            else:
                side_key = 'Leg_Image_Left' if avg_cx < width / 2 else 'Leg_Image_Right'
            
            points_dict = {}
            for b in leg_boxes:
                x1, y1, x2, y2 = b['coords']
                cls_name = b['cls']
                
                crop = img_bgr[int(y1):int(y2), int(x1):int(x2)]
                if crop.size == 0: continue
                
                aug = self.transform(image=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))['image'].unsqueeze(0).to(DEVICE)
                with torch.no_grad(): preds = self.hrnet(aug).cpu().numpy()[0]
                
                indices = [0, 1] if 'k' in cls_name else ([2, 3, 4, 5, 6, 7] if 'x' in cls_name else [8, 9])
                for idx in indices:
                    lx, ly = (preds[idx][0] + 1) / 2 * IMG_SIZE[0], (preds[idx][1] + 1) / 2 * IMG_SIZE[1]
                    gx, gy = self.map_coords_back((lx, ly), (x1, y1, x2 - x1, y2 - y1))
                    points_dict[idx] = (gx, gy)
                    cv2.circle(vis_img, (gx, gy), 10, (0, 255, 0), -1)

            if len(points_dict) > 0:
                print(f"   📐 测算第 {i+1} 条腿 ({side_key}) ...")
                calc = GeometryCalculator(points_dict, side_key=side_key, pixel_spacing=scale_mm_per_px)
                metrics = calc.execute_analysis()
                calc.draw_on_image(vis_img, metrics)

        base_name, ext = os.path.splitext(os.path.basename(img_path))
        if ext == '': ext = '.jpg' 
        save_path = os.path.join(OUTPUT_FOLDER, f"measured_{base_name}{ext}")
        
        cv2.imencode(ext, vis_img)[1].tofile(save_path)
        print(f"   ✅ 完成！保存至: {save_path}")

if __name__ == "__main__":
    pipeline = OrthoPipeline()
    pipeline.process_folder()