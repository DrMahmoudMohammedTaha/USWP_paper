import os
import cv2
import numpy as np
from PIL import Image

# Graceful imports for environments where these packages are not installed yet
try:
    import mediapipe as mp
    MEDIAPIPE_AVAILABLE = True
except ImportError:
    MEDIAPIPE_AVAILABLE = False

try:
    from segment_anything import sam_model_registry, SamPredictor
    SAM_AVAILABLE = True
except ImportError:
    SAM_AVAILABLE = False


class PedestrianGEIPipeline:
    """
    USWP Pipeline for extracting pedestrian silhouettes using MediaPipe Pose and SAM,
    and averaging them to compute the Gait Energy Image (GEI).
    """
    def __init__(self, sam_checkpoint=None, model_type="vit_h", device="cpu"):
        self.device = device
        self.sam_checkpoint = sam_checkpoint
        self.model_type = model_type
        self.predictor = None
        
        # Initialize MediaPipe Pose if available
        if MEDIAPIPE_AVAILABLE:
            self.mp_pose = mp.solutions.pose
            self.pose = self.mp_pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                min_detection_confidence=0.5,
                min_tracking_confidence=0.5
            )
        else:
            print("[Warning] MediaPipe is not installed. Will use fallback silhouette extraction.")

        # Initialize SAM if available and checkpoint exists
        if SAM_AVAILABLE and sam_checkpoint and os.path.exists(sam_checkpoint):
            print(f"Initializing SAM ({model_type}) from {sam_checkpoint} on {device}...")
            sam = sam_model_registry[model_type](checkpoint=sam_checkpoint)
            sam.to(device=device)
            self.predictor = SamPredictor(sam)
        else:
            if not SAM_AVAILABLE:
                print("[Warning] segment-anything is not installed.")
            elif not sam_checkpoint:
                print("[Warning] SAM checkpoint path not provided.")
            else:
                print(f"[Warning] SAM checkpoint not found at {sam_checkpoint}.")
            print("Will use threshold-based fallback silhouette extraction.")

    def get_pose_landmarks(self, frame_rgb):
        """
        Runs MediaPipe Pose to extract body landmarks.
        Returns coordinates in absolute pixel space (x, y) and landmarks list.
        """
        if not MEDIAPIPE_AVAILABLE:
            return None, None
            
        h, w, _ = frame_rgb.shape
        results = self.pose.process(frame_rgb)
        
        if not results.pose_landmarks:
            return None, None
            
        landmarks = []
        for lm in results.pose_landmarks.landmark:
            # MediaPipe outputs normalized coordinates [0.0, 1.0]
            cx, cy = int(lm.x * w), int(lm.y * h)
            landmarks.append((cx, cy, lm.visibility))
            
        return landmarks, results.pose_landmarks

    def get_sam_prompt(self, landmarks, frame_shape):
        """
        Calculates prompt points or bounding box from pose landmarks for SAM.
        Focuses on torso landmarks (shoulders and hips) to get a stable prompt.
        """
        h, w = frame_shape[:2]
        if not landmarks or len(landmarks) < 25:
            # Fallback prompt in the center of the frame
            return np.array([[w // 2, h // 2]]), np.array([1]), None
            
        # Landmarks index:
        # 11: left_shoulder, 12: right_shoulder
        # 23: left_hip, 24: right_hip
        torso_indices = [11, 12, 23, 24]
        valid_points = [landmarks[i] for i in torso_indices if landmarks[i][2] > 0.5]
        
        if valid_points:
            # Center of the torso as a point prompt
            center_x = int(sum(pt[0] for pt in valid_points) / len(valid_points))
            center_y = int(sum(pt[1] for pt in valid_points) / len(valid_points))
            input_point = np.array([[center_x, center_y]])
            input_label = np.array([1]) # 1 indicates foreground point
        else:
            input_point = np.array([[w // 2, h // 2]])
            input_label = np.array([1])

        # Bounding box of all visible landmarks with margin
        visible_xs = [pt[0] for pt in landmarks if pt[2] > 0.3]
        visible_ys = [pt[1] for pt in landmarks if pt[2] > 0.3]
        
        if visible_xs and visible_ys:
            min_x, max_x = max(0, min(visible_xs)), min(w - 1, max(visible_xs))
            min_y, max_y = max(0, min(visible_ys)), min(h - 1, max(visible_ys))
            # Add 10% padding
            pad_x = int((max_x - min_x) * 0.1)
            pad_y = int((max_y - min_y) * 0.1)
            bbox = np.array([
                max(0, min_x - pad_x),
                max(0, min_y - pad_y),
                min(w - 1, max_x + pad_x),
                min(h - 1, max_y + pad_y)
            ])
        else:
            bbox = None
            
        return input_point, input_label, bbox

    def segment_frame(self, frame, fallback_threshold=127):
        """
        Segments a single frame to extract the pedestrian silhouette.
        Uses SAM if available, otherwise falls back to basic thresholding.
        """
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, _ = frame.shape
        
        if self.predictor is not None:
            # Retrieve pose landmarks
            landmarks, _ = self.get_pose_landmarks(frame_rgb)
            input_point, input_label, bbox = self.get_sam_prompt(landmarks, frame.shape)
            
            # Predict silhouette mask using SAM
            self.predictor.set_image(frame_rgb)
            masks, scores, logits = self.predictor.predict(
                point_coords=input_point,
                point_labels=input_label,
                box=bbox,
                multimask_output=False,
            )
            # Take the best mask (binary mask of shape HxW)
            mask = masks[0].astype(np.uint8) * 255
            return mask
        else:
            # Fallback: Background subtraction / Thresholding
            # Convert to gray, blur, and apply Otsu thresholding
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            
            # Simple foreground extraction: assume background is dark or different
            _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            
            # Check if mask needs to be inverted (pedestrian should be white)
            # Typically, pedestrian occupies smaller area than background
            if np.sum(mask == 255) > (h * w) / 2:
                mask = cv2.bitwise_not(mask)
                
            return mask

    def process_video(self, video_path, target_size=(88, 88), max_frames=60):
        """
        Processes a video file to extract frame silhouettes and calculate the GEI.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video at {video_path}")
            
        silhouettes = []
        frame_count = 0
        
        while cap.isOpened() and frame_count < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
                
            # Segment frame
            mask = self.segment_frame(frame)
            
            # Crop mask to pedestrian bounding box to align and normalize
            coords = cv2.findNonZero(mask)
            if coords is not None:
                x, y, w, h = cv2.boundingRect(coords)
                cropped_mask = mask[y:y+h, x:x+w]
                # Resize to standard size
                resized_mask = cv2.resize(cropped_mask, target_size, interpolation=cv2.INTER_LINEAR)
            else:
                # If no pedestrian detected, resize full mask
                resized_mask = cv2.resize(mask, target_size, interpolation=cv2.INTER_LINEAR)
                
            silhouettes.append(resized_mask)
            frame_count += 1
            
        cap.release()
        
        if not silhouettes:
            # Return blank GEI if no silhouettes extracted
            return np.zeros(target_size, dtype=np.float32)
            
        # Compute GEI by averaging silhouettes
        silhouettes_arr = np.array(silhouettes, dtype=np.float32) / 255.0
        gei = np.mean(silhouettes_arr, axis=0)
        
        # Scale to [0, 255] and return as uint8 image
        gei = (gei * 255.0).astype(np.uint8)
        return gei

    def save_gei(self, gei, save_path):
        """Saves a GEI array as an image file."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        cv2.imwrite(save_path, gei)
        print(f"GEI successfully saved to {save_path}")
