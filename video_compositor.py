import numpy as np
import cv2
from moviepy import VideoClip, AudioFileClip, ImageClip, CompositeVideoClip
from design_system import PostProcessor
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import os
import math
import glob
import random

class VideoCompositor:
    def __init__(self, vw, vh, fps=30):
        self.vw, self.vh = vw, vh
        self.fps = fps
        # Try to find a modern Japanese font
        self.font_paths = [
            "C:/Windows/Fonts/BIZ-UDGothicR.ttc",
            "C:/Windows/Fonts/meiryo.ttc",
            "C:/Windows/Fonts/msjh.ttc",
            "C:/Windows/Fonts/msgothic.ttc"
        ]
        self.font_path = None
        for p in self.font_paths:
            if os.path.exists(p):
                self.font_path = p
                break

    def render(self, audio_data, engine_selector, camera, theme, out_path, ratio, lyrics_segments=None, base_visual_path=""):
        sr = audio_data["sr"]
        hop = 512
        duration = audio_data["duration"]
        markers = audio_data["markers"]
        section_phases = audio_data["section_phases"]
        pb, hm, sub_e, mel_p, mel_e = audio_data["pb"], audio_data["hm"], audio_data["sub_e"], audio_data["mel_p"], audio_data["mel_e"]

        base_clip = None
        images = []
        if base_visual_path and os.path.exists(base_visual_path):
            if os.path.isdir(base_visual_path):
                # Slideshow mode
                exts = ['*.jpg', '*.jpeg', '*.png', '*.webp']
                for ext in exts:
                    images.extend(glob.glob(os.path.join(base_visual_path, ext)))
                images.sort()
            else:
                try:
                    # Check if it's a video or image
                    if base_visual_path.lower().endswith(('.mp4', '.avi', '.mov', '.mkv')):
                        from moviepy import VideoFileClip
                        base_clip = VideoFileClip(base_visual_path)
                    else:
                        images = [base_visual_path]
                except Exception as e:
                    print(f"Failed to load base visual: {e}")

        # Pre-calculate Ken Burns paths for images
        kb_paths = []
        for _ in range(len(markers)):
            # Start and end rects: (center_x, center_y, zoom)
            kb_paths.append({
                'start': (random.uniform(0.45, 0.55), random.uniform(0.45, 0.55), random.uniform(1.0, 1.1)),
                'end': (random.uniform(0.4, 0.6), random.uniform(0.4, 0.6), random.uniform(1.1, 1.3))
            })

        # Cache for loaded images to avoid re-reading every frame
        img_cache = {}

        def get_image_frame(path):
            if path not in img_cache:
                try:
                    # np.fromfile + imdecode handles Unicode/Japanese paths on Windows
                    buf = np.fromfile(path, dtype=np.uint8)
                    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                except Exception:
                    img = cv2.imread(path)
                if img is not None:
                    img_cache[path] = img
            return img_cache.get(path)

        def make_frame(t):
            # 1. Base Canvas (Background Layer)
            frame = np.zeros((self.vh, self.vw, 3), dtype=np.uint8)
            idx = min(int((t * sr) / hop), len(pb)-1)
            
            s_idx = 0
            for i in range(len(markers)-1):
                if markers[i] <= idx < markers[i+1]: s_idx = i; break
            
            phase = section_phases[s_idx]
            engine, palette = engine_selector(t, idx, s_idx, phase)

            # --- Style or Visual Main Mode ---
            current_visual_frame = None
            
            if base_clip is not None:
                try:
                    t_visual = t % base_clip.duration if base_clip.duration else 0
                    b_frame = base_clip.get_frame(t_visual)
                    current_visual_frame = cv2.cvtColor(b_frame, cv2.COLOR_RGB2BGR)
                except: pass
            elif images:
                img_path = images[s_idx % len(images)]
                try:
                    b_frame = get_image_frame(img_path)
                    if b_frame is not None:
                        # Apply Ken Burns
                        kb = kb_paths[s_idx]
                        sec_start = markers[s_idx] * hop / sr
                        sec_end = markers[s_idx+1] * hop / sr if s_idx+1 < len(markers) else duration
                        progress = (t - sec_start) / max(0.1, sec_end - sec_start)
                        progress = min(1.0, max(0.0, progress))

                        cx = kb['start'][0] + (kb['end'][0] - kb['start'][0]) * progress
                        cy = kb['start'][1] + (kb['end'][1] - kb['start'][1]) * progress
                        zm = kb['start'][2] + (kb['end'][2] - kb['start'][2]) * progress

                        # Beat-reactive zoom addition
                        zm += 0.2 * pb[idx]

                        bh, bw = b_frame.shape[:2]
                        target_ratio = self.vw / self.vh

                        # Calculate crop size (ensure at least 1px to avoid cv2.resize crash)
                        crop_w = max(1, int(bw / zm))
                        crop_h = max(1, int(crop_w / target_ratio))
                        if crop_h > bh:
                            crop_h = max(1, bh)
                            crop_w = max(1, int(crop_h * target_ratio))
                        # Clamp so crop never exceeds image bounds
                        crop_w = min(crop_w, bw)
                        crop_h = min(crop_h, bh)

                        x1 = int(bw * cx - crop_w / 2)
                        y1 = int(bh * cy - crop_h / 2)

                        x1 = max(0, min(bw - crop_w, x1))
                        y1 = max(0, min(bh - crop_h, y1))

                        cropped = b_frame[y1:y1+crop_h, x1:x1+crop_w]
                        if cropped.size > 0:
                            current_visual_frame = cv2.resize(cropped, (self.vw, self.vh))
                except Exception as e:
                    print(f"Image processing error: {e}")

            if current_visual_frame is not None:
                b_frame = current_visual_frame
                
                # --- ENHANCED OTO MAD EFFECTS ---
                
                # 1. Beat Flash / Invert
                if pb[idx] > 0.92 and (idx % 4 == 0):
                    if random.random() > 0.7: # Random inversion
                        b_frame = 255 - b_frame
                    else: # White flash
                        flash_intensity = (pb[idx] - 0.9) * 8
                        b_frame = cv2.addWeighted(b_frame, 1.0, np.full_like(b_frame, 255), flash_intensity, 0)
                
                # 2. RGB Glitch / Channel Shift
                if pb[idx] > 0.8 and random.random() > 0.8:
                    shift = int(20 * pb[idx])
                    channels = list(cv2.split(b_frame))
                    channels[0] = np.roll(channels[0], shift, axis=1) # Blue
                    channels[2] = np.roll(channels[2], -shift, axis=1) # Red
                    b_frame = cv2.merge(channels)
                
                # 3. Screen Flip / Mirror
                if pb[idx] > 0.95 and (idx % 8 == 0):
                    mode = random.choice([0, 1, -1]) # vertical, horizontal, both
                    b_frame = cv2.flip(b_frame, mode)
                
                # 4. Screen Split / Mirroring
                if phase == 3 and pb[idx] > 0.85 and (idx % 16 == 0):
                    half = cv2.resize(b_frame, (self.vw // 2, self.vh))
                    b_frame[:, :self.vw//2] = half
                    b_frame[:, self.vw//2:] = cv2.flip(half, 1)

                frame = b_frame
            else:
                # 2. Draw Style (Background/Midground)
                engine.draw(frame, t, palette, hm[idx], pb[idx], hm[idx], sub_e[idx], mel_p[max(0, idx-100):idx], mel_e[max(0, idx-100):idx], "LR", phase, theme)
            # -------------------------------
            
            # 3. Camera & Effects
            is_beat = pb[idx] > 0.8 and (idx % 8 == 0)
            camera.update(pb[idx], is_beat)
            frame = camera.apply(frame)
            frame = PostProcessor.apply_effects(frame, pb[idx], hm[idx], theme)
            
            # 4. Foreground Elements (Only for procedural styles)
            if base_clip is None:
                r = int(((80 + 20*phase) + 180 * pb[idx]) * theme.line_weight / 2)
                if ratio == "9:16": r = int(r * 0.7)
                
                if hasattr(engine, "draw_center"):
                    engine.draw_center(frame, r, palette, theme, phase, t)
                else:
                    cv2.circle(frame, (self.vw//2, self.vh//2), r, palette[2], int(theme.line_weight + phase), cv2.LINE_AA)
                
                if not getattr(engine, "suppress_center_circle", False):
                    cv2.circle(frame, (self.vw//2, self.vh//2), r + 20, (255, 255, 255), max(1, int((5 + 5*phase) * hm[idx])))
            
            # 5. Lyrics Layer (AI Generated)
            if lyrics_segments:
                current_text = ""
                for segment in lyrics_segments:
                    if segment['start'] <= t <= segment['end']:
                        current_text = segment['text']
                        break
                
                if current_text:
                    # Render text with PIL for Japanese support
                    pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    draw = ImageDraw.Draw(pil_img)
                    
                    font_size = int(40 + 20 * pb[idx])
                    try:
                        font = ImageFont.truetype(self.font_path, font_size) if self.font_path else ImageFont.load_default()
                    except:
                        font = ImageFont.load_default()

                    # --- ADVANCED LYRIC STYLES ---
                    lyric_style = "typography" if "story" in theme.name or "lofi" in theme.name else ("starwars" if phase == 3 and "Anime" in theme.name else "dynamic")
                    
                    if lyric_style == "starwars":
                        # (Star Wars logic remains same but with better colors)
                        bbox = draw.textbbox((0, 0), current_text, font=font)
                        text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                        txt_surf = Image.new('RGBA', (text_w + 100, text_h + 40), (0, 0, 0, 0))
                        d_txt = ImageDraw.Draw(txt_surf)
                        # Draw outline
                        for ox, oy in [(-2,-2),(2,2),(-2,2),(2,-2)]:
                             d_txt.text((50+ox, 20+oy), current_text, font=font, fill=(0,0,0))
                        d_txt.text((50, 20), current_text, font=font, fill=(255, 255, 100))
                        
                        seg_duration = segment['end'] - segment['start']
                        progress = (t - segment['start']) / max(0.1, seg_duration)
                        
                        src_pts = np.float32([[0, 0], [text_w+100, 0], [text_w+100, text_h+40], [0, text_h+40]])
                        dst_pts = np.float32([[self.vw*0.2, 0], [self.vw*0.8, 0], [self.vw, self.vh*0.5], [0, self.vh*0.5]])
                        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
                        txt_np = cv2.cvtColor(np.array(txt_surf), cv2.COLOR_RGBA2BGRA)
                        warped = cv2.warpPerspective(txt_np, M, (self.vw, self.vh))
                        
                        y_off = int(self.vh * (0.8 - 0.7 * progress))
                        if y_off >= 0 and y_off + warped.shape[0] <= self.vh:
                            alpha = warped[:, :, 3] / 255.0
                            for c in range(3):
                                frame[y_off:y_off+warped.shape[0], :, c] = (frame[y_off:y_off+warped.shape[0], :, c] * (1 - alpha) + warped[:, :, c] * alpha).astype(np.uint8)
                    
                    elif lyric_style == "typography":
                        # Minimalist/Kinetic Typography Style
                        bbox = draw.textbbox((0, 0), current_text, font=font)
                        text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                        
                        # Central placement, slight fade in/out
                        seg_duration = segment['end'] - segment['start']
                        progress = (t - segment['start']) / max(0.1, seg_duration)
                        alpha_val = int(255 * math.sin(progress * math.pi))
                        
                        # Background dark overlay for visibility
                        overlay = frame.copy()
                        cv2.rectangle(overlay, (0, self.vh//2-50), (self.vw, self.vh//2+50), (0,0,0), -1)
                        cv2.addWeighted(overlay, 0.4 * (alpha_val/255.0), frame, 1.0 - 0.4 * (alpha_val/255.0), 0, frame)
                        
                        text_x, text_y = (self.vw - text_w) // 2, (self.vh - text_h) // 2
                        # High visibility outline
                        for ox, oy in [(-2,-2),(2,2),(-2,2),(2,-2)]:
                             draw.text((text_x+ox, text_y+oy), current_text, font=font, fill=(0,0,0))
                        draw.text((text_x, text_y), current_text, font=font, fill=(255,255,255))
                        frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

                    else:
                        # Dynamic/Bouncing Style (Improved)
                        bbox = draw.textbbox((0, 0), current_text, font=font)
                        text_w, text_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
                        # Reduced bounce for better readability
                        bounce = int(10 * math.sin(t * 8)) if pb[idx] > 0.7 else 0
                        text_x, text_y = (self.vw - text_w) // 2, int(self.vh * 0.8) + bounce
                        
                        # Thick outline
                        for ox, oy in [(-3,-3),(3,3),(-3,3),(3,-3),(0,3),(0,-3),(3,0),(-3,0)]:
                             draw.text((text_x+ox, text_y+oy), current_text, font=font, fill=(20,20,20))
                        draw.text((text_x, text_y), current_text, font=font, fill=(255,255,255))
                        frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

            # Transition flash
            if (idx - markers[s_idx]) < 10:
                flash = 1.0 - (idx - markers[s_idx]) / 10
                cv2.addWeighted(frame, 1.0, np.full_like(frame, 255), 0.4 * flash, 0, dst=frame)
            
            return frame

        return make_frame, duration
