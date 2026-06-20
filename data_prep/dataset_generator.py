import os
import cv2
import numpy as np
import random
from PIL import Image

class SyntheticGEIGenerator:
    """
    Simulates pedestrian walking patterns and actions frame-by-frame to generate
    synthetic Gait Energy Images (GEIs) for 4 classes:
    - Walk-Front: Symmetrical frontal walking, small stride width
    - Walk-Side: Profile walking with wide leg crossing
    - Drunkenness: Asymmetric walking, high torso tilt, erratic swaying
    - Violent: Walking combined with sudden movements like punching/kicking
    """
    def __init__(self, size=(88, 88)):
        self.size = size
        self.h, self.w = size

    def draw_silhouette_frame(self, class_name, phase, tilt=0, scale=1.0, noise=0.0):
        """
        Draws a single binary silhouette frame for a given class at a gait phase [0, 2*pi].
        """
        frame = np.zeros((self.h, self.w), dtype=np.uint8)
        
        # Base scale factor
        r_scale = scale
        
        # Center coordinates
        cx = self.w // 2
        cy = self.h // 2
        
        # Body vertical segments (approximate height: head at y=15, torso at y=35, legs to y=80)
        # Apply tilt to torso and head
        tilt_rad = np.radians(tilt)
        cos_t = np.cos(tilt_rad)
        sin_t = np.sin(tilt_rad)
        
        def transform(x, y):
            # Translate to pelvis (44, 50) as pivot, rotate, scale, translate back
            px, py = cx, int(50 * r_scale)
            dx = (x - px) * r_scale
            dy = (y - py) * r_scale
            rx = px + (dx * cos_t - dy * sin_t)
            ry = py + (dx * sin_t + dy * cos_t)
            return int(rx), int(ry)

        # 1. Draw Head
        head_x, head_y = transform(cx, 16)
        head_radius = int(6 * r_scale)
        cv2.circle(frame, (head_x, head_y), head_radius, 255, -1)
        
        # 2. Draw Neck
        neck_top = transform(cx, 22)
        neck_bot = transform(cx, 26)
        cv2.line(frame, neck_top, neck_bot, 255, int(4 * r_scale))

        # 3. Draw Torso
        torso_pts = np.array([
            transform(cx - 10, 26), # top left shoulder
            transform(cx + 10, 26), # top right shoulder
            transform(cx + 8, 50),  # hip right
            transform(cx - 8, 50)   # hip left
        ], dtype=np.int32)
        cv2.fillPoly(frame, [torso_pts], 255)

        # 4. Draw Arms & Legs based on classes
        if class_name == 'Walk-Front':
            # Front view: symmetrical torso, narrow leg stance
            # Periodical leg width sway
            leg_sway = 7 * np.sin(phase)
            
            # Left leg
            l_hip = transform(cx - 5, 50)
            l_foot = transform(cx - 5 + leg_sway, 80)
            cv2.line(frame, l_hip, l_foot, 255, int(5 * r_scale))
            
            # Right leg
            r_hip = transform(cx + 5, 50)
            r_foot = transform(cx + 5 - leg_sway, 80)
            cv2.line(frame, r_hip, r_foot, 255, int(5 * r_scale))
            
            # Arms hanging slightly out and moving minorly
            arm_sway = 3 * np.cos(phase)
            l_shoulder = transform(cx - 10, 26)
            l_hand = transform(cx - 13 + arm_sway, 46)
            cv2.line(frame, l_shoulder, l_hand, 255, int(4 * r_scale))
            
            r_shoulder = transform(cx + 10, 26)
            r_hand = transform(cx + 13 - arm_sway, 46)
            cv2.line(frame, r_shoulder, r_hand, 255, int(4 * r_scale))

        elif class_name == 'Walk-Side':
            # Side view: wide leg crossing and arm swinging
            leg_span = 18 * np.sin(phase)
            
            # Pelvis/hip center
            hip = transform(cx, 50)
            
            # Leg 1
            knee_1 = transform(cx + leg_span * 0.4, 65)
            foot_1 = transform(cx + leg_span, 80)
            cv2.line(frame, hip, knee_1, 255, int(6 * r_scale))
            cv2.line(frame, knee_1, foot_1, 255, int(5 * r_scale))
            
            # Leg 2
            knee_2 = transform(cx - leg_span * 0.4, 65)
            foot_2 = transform(cx - leg_span, 80)
            cv2.line(frame, hip, knee_2, 255, int(6 * r_scale))
            cv2.line(frame, knee_2, foot_2, 255, int(5 * r_scale))
            
            # Arm swing
            arm_span = 14 * np.cos(phase)
            shoulder = transform(cx, 26)
            
            hand_1 = transform(cx + arm_span, 44)
            cv2.line(frame, shoulder, hand_1, 255, int(4 * r_scale))
            
            hand_2 = transform(cx - arm_span, 44)
            cv2.line(frame, shoulder, hand_2, 255, int(4 * r_scale))

        elif class_name == 'Drunkenness':
            # Drunk gait: heavy torso tilt (swaying), asymmetric leg stance, off-balance
            # Phase is modified erratically
            sway_tilt = tilt + 18 * np.sin(phase * 0.5)
            
            # Recalculate transform with dynamic sway tilt
            drunk_tilt_rad = np.radians(sway_tilt)
            d_cos = np.cos(drunk_tilt_rad)
            d_sin = np.sin(drunk_tilt_rad)
            
            def d_transform(x, y):
                px, py = cx, int(50 * r_scale)
                dx = (x - px) * r_scale
                dy = (y - py) * r_scale
                rx = px + (dx * d_cos - dy * d_sin)
                ry = py + (dx * d_sin + dy * d_cos)
                return int(rx), int(ry)
                
            # Re-draw head and torso with the new tilt
            frame.fill(0)
            h_x, h_y = d_transform(cx, 16)
            cv2.circle(frame, (h_x, h_y), int(6 * r_scale), 255, -1)
            cv2.line(frame, d_transform(cx, 22), d_transform(cx, 26), 255, int(4 * r_scale))
            t_pts = np.array([
                d_transform(cx - 11, 26),
                d_transform(cx + 11, 26),
                d_transform(cx + 9, 50),
                d_transform(cx - 9, 50)
            ], dtype=np.int32)
            cv2.fillPoly(frame, [t_pts], 255)
            
            # Legs: wide, staggering, asymmetric swing
            l_leg_sway = 14 * np.sin(phase) + 4
            r_leg_sway = 8 * np.cos(phase * 1.5) - 6
            
            l_hip = d_transform(cx - 6, 50)
            l_foot = d_transform(cx - 10 + l_leg_sway, 80)
            cv2.line(frame, l_hip, l_foot, 255, int(6 * r_scale))
            
            r_hip = d_transform(cx + 6, 50)
            r_foot = d_transform(cx + 10 + r_leg_sway, 80)
            cv2.line(frame, r_hip, r_foot, 255, int(6 * r_scale))
            
            # Arms: flailing or asymmetrical hanging
            l_sh = d_transform(cx - 11, 26)
            r_sh = d_transform(cx + 11, 26)
            
            l_hd = d_transform(cx - 20 + 8 * np.sin(phase), 40)
            r_hd = d_transform(cx + 15 + 12 * np.cos(phase), 45)
            
            cv2.line(frame, l_sh, l_hd, 255, int(4 * r_scale))
            cv2.line(frame, r_sh, r_hd, 255, int(4 * r_scale))

        elif class_name == 'Violent':
            # Violent: either boxing (punching arms high) or kicking (leg extended high)
            # We randomly select a boxing cycle or kicking cycle
            cycle_type = 'boxing' if (int(phase * 10) % 20 < 10) else 'kicking'
            
            if cycle_type == 'boxing':
                # Torso tilted forward
                t_forward = tilt + 8
                tf_rad = np.radians(t_forward)
                tf_cos = np.cos(tf_rad)
                tf_sin = np.sin(tf_rad)
                
                def tf_transform(x, y):
                    px, py = cx, int(50 * r_scale)
                    dx = (x - px) * r_scale
                    dy = (y - py) * r_scale
                    rx = px + (dx * tf_cos - dy * tf_sin)
                    ry = py + (dx * tf_sin + dy * tf_cos)
                    return int(rx), int(ry)
                
                # Re-draw head & torso
                frame.fill(0)
                h_x, h_y = tf_transform(cx, 16)
                cv2.circle(frame, (h_x, h_y), int(6 * r_scale), 255, -1)
                t_pts = np.array([
                    tf_transform(cx - 10, 26), tf_transform(cx + 10, 26),
                    tf_transform(cx + 8, 50), tf_transform(cx - 8, 50)
                ], dtype=np.int32)
                cv2.fillPoly(frame, [t_pts], 255)
                
                # Legs in semi-squat stance (front view wide)
                l_hip = tf_transform(cx - 6, 50)
                l_foot = tf_transform(cx - 14, 80)
                cv2.line(frame, l_hip, l_foot, 255, int(6 * r_scale))
                
                r_hip = tf_transform(cx + 6, 50)
                r_foot = tf_transform(cx + 14, 80)
                cv2.line(frame, r_hip, r_foot, 255, int(6 * r_scale))
                
                # Arms: punching!
                l_sh = tf_transform(cx - 10, 26)
                r_sh = tf_transform(cx + 10, 26)
                
                # Alternate punches based on phase
                punch_ext = 22 * (0.5 + 0.5 * np.sin(phase * 2))
                l_hand = tf_transform(cx - 10 - punch_ext, 24 - 4 * np.cos(phase))
                r_hand = tf_transform(cx + 10 + (22 - punch_ext), 24 + 4 * np.cos(phase))
                
                cv2.line(frame, l_sh, l_hand, 255, int(5 * r_scale))
                cv2.line(frame, r_sh, r_hand, 255, int(5 * r_scale))
                
            else:
                # Kicking!
                # One leg is kicked high and outward
                kick_ext = 25 * (0.5 + 0.5 * np.sin(phase))
                
                # Stand leg
                l_hip = transform(cx - 5, 50)
                l_foot = transform(cx - 10, 80)
                cv2.line(frame, l_hip, l_foot, 255, int(6 * r_scale))
                
                # Kick leg
                r_hip = transform(cx + 5, 50)
                r_foot = transform(cx + 10 + kick_ext, 80 - kick_ext * 0.8)
                cv2.line(frame, r_hip, r_foot, 255, int(6 * r_scale))
                
                # Guard arms
                l_sh = transform(cx - 10, 26)
                l_hd = transform(cx - 15, 32)
                cv2.line(frame, l_sh, l_hd, 255, int(4 * r_scale))
                
                r_sh = transform(cx + 10, 26)
                r_hd = transform(cx + 12, 32)
                cv2.line(frame, r_sh, r_hd, 255, int(4 * r_scale))

        # Add binary pixel noise if requested
        if noise > 0:
            noise_mask = np.random.rand(*frame.shape) < noise
            frame[noise_mask] = 255 - frame[noise_mask]
            
        return frame

    def generate_gei(self, class_name, num_frames=24, tilt=0, scale=1.0, noise=0.0):
        """
        Generates a synthetic GEI by averaging a sequence of silhouette frames.
        """
        frames = []
        phases = np.linspace(0, 2 * np.pi, num_frames, endpoint=False)
        
        # Add slight randomized variables to make each sample unique
        indiv_tilt = tilt + random.uniform(-4, 4)
        indiv_scale = scale * random.uniform(0.92, 1.08)
        
        for phase in phases:
            f = self.draw_silhouette_frame(
                class_name=class_name,
                phase=phase,
                tilt=indiv_tilt,
                scale=indiv_scale,
                noise=noise
            )
            frames.append(f)
            
        # Compute the Gait Energy Image (average of all silhouettes)
        frames_arr = np.array(frames, dtype=np.float32) / 255.0
        gei = np.mean(frames_arr, axis=0)
        
        # Normalize and convert to uint8
        gei = (gei * 255.0).astype(np.uint8)
        
        # Apply slight random translation & rotation to simulate segmentation/cropping errors
        h, w = gei.shape
        tx = random.randint(-2, 2)
        ty = random.randint(-2, 2)
        rot = random.uniform(-3.0, 3.0)
        
        M = cv2.getRotationMatrix2D((w // 2, h // 2), rot, 1.0)
        M[0, 2] += tx
        M[1, 2] += ty
        
        gei = cv2.warpAffine(gei, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        
        return gei


def generate_uswp_dataset(base_dir, samples_per_class=(100, 20, 20), size=(88, 88)):
    """
    Generates the entire synthetic USWP dataset split into train, val, and test splits.
    base_dir: Root directory to save the dataset.
    samples_per_class: Tuple containing (num_train, num_val, num_test) per class.
    """
    classes = ['Walk-Front', 'Walk-Side', 'Drunkenness', 'Violent']
    splits = ['train', 'val', 'test']
    counts = dict(zip(splits, samples_per_class))
    
    gen = SyntheticGEIGenerator(size=size)
    print(f"Generating synthetic USWP dataset at: {base_dir}")
    print(f"Classes: {classes}")
    print(f"Splits count: {counts}")
    
    total_generated = 0
    
    for split in splits:
        num_samples = counts[split]
        for class_name in classes:
            class_dir = os.path.join(base_dir, split, class_name)
            os.makedirs(class_dir, exist_ok=True)
            
            # Class-specific default parameters
            default_tilt = 0
            default_noise = 0.01
            
            if class_name == 'Drunkenness':
                default_tilt = 8  # default average stagger tilt
                default_noise = 0.03 # drunk silhouettes tend to be noisier
            elif class_name == 'Violent':
                default_tilt = -3
                default_noise = 0.02
                
            for i in range(num_samples):
                # Generate GEI
                gei = gen.generate_gei(
                    class_name=class_name,
                    num_frames=24,
                    tilt=default_tilt,
                    scale=1.0,
                    noise=default_noise
                )
                
                # Save image
                img_path = os.path.join(class_dir, f"{split}_{class_name.lower()}_{i:04d}.png")
                cv2.imwrite(img_path, gei)
                total_generated += 1
                
    print(f"Dataset generation complete. Created {total_generated} GEI images successfully.")

if __name__ == '__main__':
    # Test script locally
    workspace_dir = r"d:\1- Academic Research\_AcademicPapers\pedestrian - USWP"
    data_dir = os.path.join(workspace_dir, "experiment", "data", "uswp_dataset")
    generate_uswp_dataset(data_dir, samples_per_class=(10, 5, 5))
