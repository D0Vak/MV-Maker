import cv2
import numpy as np
from design_system import draw_vignette

class StyleCyberFusion:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        frame[:, :] = [int(c * 0.1) for c in pal[0]]
        # 1. Background Cells
        gs = 60 - (phase * 10)
        for y in range(0, h, gs):
            for x in range(0, w, gs):
                np.random.seed(x * 9 + y + int(t * 12))
                if np.random.random() > (0.96 - 0.05 * phase * intensity):
                    cv2.rectangle(frame, (x, y), (x+gs-4, y+gs-4), [int(c*0.4) for c in pal[1]], -1)
        # 2. Vibrating Electric String
        overlay = frame.copy()
        for i in range(1, len(mel_p)):
            if mel_e[i] < 0.2: continue
            vib = (10 + phase*5) * np.sin(t * 50 + i * 0.5) * mel_e[i]
            x_c, x_p = int(w * i / 100), int(w * (i-1) / 100)
            y_c, y_p = int(h * (0.1 + 0.8 * (1 - mel_p[i]/84)) + vib), int(h * (0.1 + 0.8 * (1 - mel_p[i-1]/84)) + vib)
            cv2.line(overlay, (x_p, y_p), (x_c, y_c), pal[2], int(theme.line_weight * (2 + phase)), cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.5 + 0.1*phase, frame, 0.5 - 0.1*phase, 0, dst=frame)

    def draw_center(self, frame, r, pal, theme, phase, t):
        cx, cy = frame.shape[1]//2, frame.shape[0]//2
        pts = []
        for i in range(6):
            a = i * np.pi / 3
            pts.append([int(cx + r * np.cos(a)), int(cy + r * np.sin(a))])
        cv2.polylines(frame, [np.array(pts, np.int32)], True, pal[2], int(theme.line_weight + phase), cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), int(r*0.4), pal[1], -1)

class StyleAnimePlus:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        # 1. Sky
        c1, c2 = np.array(pal[1]) * 0.3, np.array(pal[0]) * 0.6
        for y in range(h): frame[y, :] = (c1 * (1 - y/h) + c2 * (y/h)).astype(np.uint8)
        # 2. Clouds
        for i in range(3 + phase):
            np.random.seed(i * 111)
            spd = (10 + i*5) * (0.5 + 0.5*phase)
            tr = w + 500
            cx = (np.random.randint(0, tr) + int(t * spd)) % tr - 500
            cy = np.random.randint(50, h // 2)
            cv2.circle(frame, (int(cx), cy), 70, [int(c * 0.45) for c in pal[2]], -1)
            cv2.circle(frame, (int(cx)+50, cy+15), 50, [int(c * 0.45) for c in pal[2]], -1)
        # 3. Weather
        if phase >= 3 and intensity > 0.7:
            if np.random.random() > 0.96: cv2.rectangle(frame, (0,0), (w,h), (255,255,255), -1)
        if phase >= 2:
            for _ in range(int(10 * phase * theme.line_weight / 2)):
                rx, ry = (np.random.randint(0, w) + int(t*20))%w, (np.random.randint(0, h) + int(t*50))%h
                cv2.line(frame, (rx, ry), (rx-2, ry+10), (200, 200, 255), 1)
        draw_vignette(frame, 0.5 + 0.2*phase)

    def draw_center(self, frame, r, pal, theme, phase, t):
        cx, cy = frame.shape[1]//2, frame.shape[0]//2
        for i in range(12):
            a = i * np.pi / 6
            cv2.line(frame, (int(cx + r*0.8*np.cos(a)), int(cy + r*0.8*np.sin(a))), 
                     (int(cx + r*1.5*np.cos(a)), int(cy + r*1.5*np.sin(a))), pal[2], int(theme.line_weight))
        cv2.circle(frame, (cx, cy), r, pal[1], -1)
        cv2.circle(frame, (cx, cy), int(r * 1.1), (255, 255, 255), 1)

class StyleLiquidFlow:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        frame[:, :] = [int(c * 0.2) for c in pal[0]]
        # 1. Morphing Blobs
        for i in range(2 + phase):
            np.random.seed(i * 99)
            cx, cy = w/2 + w*0.2 * np.cos(t * 0.4 + i), h/2 + h*0.2 * np.sin(t * 0.6 + i)
            pts = []
            for v in range(12):
                a = 2 * np.pi * v / 12
                r = 120 + (50 + 20*phase) * np.sin(t * 2 + v + i) * intensity
                pts.append([int(cx + r * np.cos(a)), int(cy + r * np.sin(a))])
            cv2.fillPoly(frame, [np.array(pts, np.int32)], [int(c * 0.4 * intensity) for c in pal[1]])
        # 2. Particles with trails
        for i in range(int(50 * phase * theme.line_weight / 2)):
            np.random.seed(i * 123)
            px, py = (np.random.randint(0, w) + int(t*40))%w, (np.random.randint(0, h) + int(t*30))%h
            cv2.line(frame, (px, py), (px - 10, py - 5), pal[2], 1)
            cv2.circle(frame, (px, py), int(theme.line_weight), pal[2], -1)

    def draw_center(self, frame, r, pal, theme, phase, t):
        cx, cy = frame.shape[1]//2, frame.shape[0]//2
        for i in range(3):
            dr = r + int(20 * np.sin(t*5 + i))
            cv2.circle(frame, (cx + i*10, cy), dr, pal[2], int(theme.line_weight))

class StyleGeometricChaos:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        frame[:, :] = [int(c * 0.1) for c in pal[0]]
        cx, cy = w//2, h//2
        for i in range(5 + phase * 2):
            np.random.seed(i * 44)
            size = (100 + 50 * phase) * intensity + np.random.randint(20, 150)
            angle = t * (1 + i * 0.3)
            pts = []
            sides = 3 + (i % 4)
            for s in range(sides):
                a = angle + 2 * np.pi * s / sides
                pts.append([int(cx + size * np.cos(a)), int(cy + size * np.sin(a))])
            cv2.polylines(frame, [np.array(pts, np.int32)], True, pal[1], int(theme.line_weight + phase), cv2.LINE_AA)
            if intensity > 0.7:
                cv2.fillPoly(frame, [np.array(pts, np.int32)], [int(c*0.2) for c in pal[2]])

    def draw_center(self, frame, r, pal, theme, phase, t):
        cx, cy = frame.shape[1]//2, frame.shape[0]//2
        pts = []
        for i in range(3):
            a = i * 2 * np.pi / 3
            pts.append([int(cx + r * np.cos(a)), int(cy + r * np.sin(a))])
        cv2.polylines(frame, [np.array(pts, np.int32)], True, pal[2], int(theme.line_weight + phase))

class StyleGlitchPulse:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        frame[:, :] = [int(c * 0.15) for c in pal[0]]
        for _ in range(int(10 * intensity * phase)):
            ry = np.random.randint(0, h)
            rh = np.random.randint(2, 30)
            cv2.rectangle(frame, (0, ry), (w, ry+rh), [int(c*0.3) for c in pal[1]], -1)
        for _ in range(int(15 * intensity * theme.line_weight / 2)):
            rx, ry = np.random.randint(0, w), np.random.randint(0, h)
            rw, rh = np.random.randint(20, 150), np.random.randint(5, 40)
            cv2.rectangle(frame, (rx, ry), (rx+rw, ry+rh), pal[2], -1 if np.random.random() > 0.5 else 2)

    def draw_center(self, frame, r, pal, theme, phase, t):
        cx, cy = frame.shape[1]//2, frame.shape[0]//2
        cv2.rectangle(frame, (cx-r, cy-r), (cx+r, cy+r), pal[1], int(theme.line_weight))
        if np.random.random() > 0.8: cv2.rectangle(frame, (cx-r-10, cy-r+5), (cx+r+10, cy+r-5), pal[2], -1)

class StyleCelestialOrbit:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        frame[:, :] = [int(c * 0.05) for c in pal[0]]
        cx, cy = w//2, h//2
        cv2.circle(frame, (cx, cy), int(40 + 80 * pb), pal[2], -1)
        for i in range(1, 5 + phase):
            r = 80 * i
            cv2.circle(frame, (cx, cy), r, [int(c*0.4) for c in pal[1]], int(theme.line_weight), cv2.LINE_AA)
            for p in range(3 + phase):
                angle = t * (0.4 + 0.1 * i) + p * (2 * np.pi / (3 + phase))
                px, py = int(cx + r * np.cos(angle)), int(cy + r * np.sin(angle))
                cv2.circle(frame, (px, py), int(4 + 8 * hm), pal[2], -1)

    def draw_center(self, frame, r, pal, theme, phase, t):
        pass 

class StyleStormyLandscape:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        c1 = np.array(pal[0]) * 0.1
        c2 = np.array(pal[1]) * 0.2
        for y in range(h): frame[y, :] = (c1 * (1 - y/h) + c2 * (y/h)).astype(np.uint8)
        for i in range(3):
            np.random.seed(i * 100)
            pts = [[0, h]]
            for x in range(0, w + 200, 200):
                y = h - (150 + i * 100) - np.random.randint(0, 100)
                pts.append([x, y])
            pts.append([w, h])
            cv2.fillPoly(frame, [np.array(pts, np.int32)], [int(c * (0.05 + i*0.1)) for c in pal[0]])
        rain_speed = 40 + 60 * intensity
        angle = 0.1 * np.sin(t * 0.5)
        for i in range(int(150 * theme.line_weight / 2)):
            np.random.seed(i * 99)
            rx, ry = (np.random.randint(0, w) + int(t * 20)) % w, (np.random.randint(0, h) + int(t * rain_speed)) % h
            cv2.line(frame, (rx, ry), (int(rx + 30*angle), ry + 30), (160, 160, 200), 1)

    def draw_center(self, frame, r, pal, theme, phase, t):
        cx, cy = frame.shape[1]//2, frame.shape[0]//2
        cv2.circle(frame, (cx, cy), r, (100, 100, 150), 1)

class StyleStorySilhouette:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        if phase == 1: c1, c2 = np.array([20, 20, 40]), np.array([100, 60, 40])
        elif phase == 2: c1, c2 = np.array([150, 100, 40]), np.array([40, 40, 80])
        else: c1, c2 = np.array([10, 10, 20]), np.array([30, 20, 60])
        for y in range(h): frame[y, :] = (c1 * (1 - y/h) + c2 * (y/h)).astype(np.uint8)
        for i in range(2):
            np.random.seed(i * 555)
            pts = [[0, h]]
            off = int(t * (10 + i*10)) % 400
            for x in range(-off, w + 400, 400):
                y = h - (100 + i*80) - np.random.randint(0, 50)
                pts.append([x, y])
            pts.append([w, h])
            cv2.fillPoly(frame, [np.array(pts, np.int32)], [int(c * (0.1 + i*0.1)) for c in pal[0]])
        ground_y = int(h * 0.8)
        cv2.rectangle(frame, (0, ground_y), (w, h), [int(c * 0.05) for c in pal[0]], -1)
        pole_spacing = 600
        pole_offset = int(t * 300) % pole_spacing
        for x in range(w + pole_spacing, -pole_spacing, -pole_spacing):
            px = x - pole_offset
            if px < -50 or px > w + 50: continue
            cv2.rectangle(frame, (px, ground_y - 400), (px + 15, ground_y), (5, 5, 10), -1)
            cv2.line(frame, (px, ground_y - 380), (px + pole_spacing, ground_y - 360), (10, 10, 15), 1)
        cel_y = int(h * 0.3 - 100 * np.sin(t * 0.1))
        color = (255, 255, 255) if phase == 3 else (200, 220, 255)
        r_cel = int(50 + 50 * pb)
        cv2.circle(frame, (w - 200, cel_y), r_cel, color, -1)
        if phase == 3: cv2.circle(frame, (w - 200, cel_y), r_cel + 30, color, 1)

    def draw_center(self, frame, r, pal, theme, phase, t):
        pass 

class StyleRainSlowMo:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        frame[:, :] = [int(c * 0.1) for c in pal[0]]
        for i in range(10 + 5 * phase):
            np.random.seed(i * 88)
            rx = np.random.randint(0, w)
            ry = (np.random.randint(0, h) + int(t * 30)) % h
            size = int((3 + 5 * intensity) * theme.line_weight / 2)
            cv2.circle(frame, (rx, ry), size, (200, 200, 255), -1)
            cv2.circle(frame, (rx, ry), size + 4, (100, 100, 150), 1)
        for i in range(3):
            np.random.seed(i * 22 + int(t * 2))
            rx, ry = np.random.randint(0, w), h - np.random.randint(0, 50)
            r_ripple = int((t % 1) * 120 * intensity)
            cv2.ellipse(frame, (rx, ry), (r_ripple, r_ripple//4), 0, 0, 360, (150, 150, 200), int(theme.line_weight))

    def draw_center(self, frame, r, pal, theme, phase, t):
        cx, cy = frame.shape[1]//2, frame.shape[0]//2
        cv2.circle(frame, (cx, cy), r, pal[2], 1)
        cv2.circle(frame, (cx, cy), r+10, pal[1], 1)

class StyleCyberCity:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        frame[:, :] = [int(c * 0.05) for c in pal[0]]
        for i in range(15):
            np.random.seed(i * 33)
            bw = int(w * 0.1)
            bx = i * bw - bw
            bounce = int(50 * pb * np.sin(t * 2 + i))
            bh = int(h * 0.3) + np.random.randint(0, h // 2) + bounce
            cv2.rectangle(frame, (bx, h - bh), (bx + bw, h), [int(c * (0.1 + 0.05*i)) for c in pal[1]], -1)
            if intensity > 0.4:
                for wy in range(h - bh + 20, h, 40):
                    for wx in range(bx + 15, bx + bw - 15, 25):
                        if np.random.random() > 0.6:
                            c_win = pal[2] if np.random.random() > 0.8 else [int(c*0.4) for c in pal[2]]
                            cv2.rectangle(frame, (wx, wy), (wx+10, wy+12), c_win, -1)
        for i in range(3):
            np.random.seed(i * 999)
            if np.random.random() > 0.7:
                nx, ny = np.random.randint(0, w), np.random.randint(100, h-200)
                cv2.rectangle(frame, (nx, ny), (nx+60, ny+20), pal[2], 2)

    def draw_center(self, frame, r, pal, theme, phase, t):
        h, w = frame.shape[:2]
        cx, cy = w//2, h//2
        cv2.line(frame, (cx-r, cy), (cx+r, cy), pal[2], 1)
        cv2.line(frame, (cx, cy-r), (cx, cy+r), pal[2], 1)
        cv2.circle(frame, (cx, cy), r, pal[2], 1)

class StyleInkWash:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        frame[:, :] = [int(c * 0.9) for c in pal[0]] # Bright paper
        for i in range(2 + phase):
            np.random.seed(i * 123)
            cx, cy = w//2 + int(w*0.2 * np.cos(t*0.2 + i)), h//2 + int(h*0.2 * np.sin(t*0.3 + i))
            r = int((100 + 100 * intensity) * (1 + 0.2 * np.sin(t*2)))
            overlay = frame.copy()
            cv2.circle(overlay, (cx, cy), r, pal[1], -1)
            cv2.circle(overlay, (cx+20, cy-10), r//2, pal[2], -1)
            overlay = cv2.GaussianBlur(overlay, (0, 0), 20 + 10 * intensity)
            cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, dst=frame)

    def draw_center(self, frame, r, pal, theme, phase, t):
        cx, cy = frame.shape[1]//2, frame.shape[0]//2
        cv2.circle(frame, (cx, cy), int(r * 0.8), [int(c*0.5) for c in pal[1]], 2)
        cv2.circle(frame, (cx, cy), int(r * 0.4), pal[2], -1)

class StyleGrungeGrind:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        frame[:, :] = [int(c * 0.05) for c in pal[0]]
        for i in range(10 + 20 * phase):
            np.random.seed(i + int(t * 15))
            pts = np.array([[np.random.randint(0, w), np.random.randint(0, h)] for _ in range(3)], np.int32)
            cv2.polylines(frame, [pts], False, pal[1], int(theme.line_weight + 2 * intensity))
        if pb > 0.8:
            overlay = np.random.randint(0, 255, frame.shape, dtype=np.uint8)
            cv2.addWeighted(frame, 0.8, overlay, 0.2, 0, dst=frame)

    def draw_center(self, frame, r, pal, theme, phase, t):
        cx, cy = frame.shape[1]//2, frame.shape[0]//2
        for _ in range(5):
            pts = np.array([[cx + np.random.randint(-r, r), cy + np.random.randint(-r, r)] for _ in range(3)], np.int32)
            cv2.fillPoly(frame, [pts], pal[2])

class StylePopDynamic:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        frame[:, :] = pal[0]
        for i in range(5 + 5 * phase):
            np.random.seed(i * 44)
            bounce = abs(np.sin(t * 4 + i)) * 100 * intensity
            cx = int(w * (i+1) / 10)
            cy = int(h * 0.8 - bounce)
            cv2.circle(frame, (cx, cy), int(40 * (1 + intensity)), pal[1], -1)
            cv2.circle(frame, (cx, cy), int(50 * (1 + intensity)), pal[2], int(theme.line_weight))
        cv2.putText(frame, "POP_SYNC", (w-200, 100), cv2.FONT_HERSHEY_SIMPLEX, 1, pal[2], 3)

    def draw_center(self, frame, r, pal, theme, phase, t):
        cx, cy = frame.shape[1]//2, frame.shape[0]//2
        s = int(r * 1.2)
        cv2.rectangle(frame, (cx-s, cy-s), (cx+s, cy+s), pal[2], int(theme.line_weight * 2))
        cv2.putText(frame, "HIT!", (cx-20, cy+10), cv2.FONT_HERSHEY_SIMPLEX, 1, pal[1], 4)

class StyleGraphicArt:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        frame[:, :] = [int(c * 0.95) for c in pal[0]] 
        for i in range(20 + 20 * phase):
            np.random.seed(i * 555)
            x, y = (np.random.randint(0, w) + int(t * 10)) % w, np.random.randint(0, h)
            cv2.circle(frame, (x, y), 3, [int(c*0.3) for c in pal[1]], -1)
        for i in range(2):
            np.random.seed(i * 123)
            r_big = 200 + 100 * intensity
            cv2.circle(frame, (w, 0), int(r_big), [int(c*0.2) for c in pal[2]], int(theme.line_weight * 5))
            cv2.circle(frame, (0, h), int(r_big * 0.5), [int(c*0.2) for c in pal[1]], -1)
        for i in range(10):
            bh = int(100 * pb * (1 + i*0.1))
            cv2.rectangle(frame, (100 + i*20, h-50-bh), (110 + i*20, h-50), pal[2], -1)
        cv2.putText(frame, "AUDIO_SYNC_V2", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [int(c*0.3) for c in pal[0]], 2)

    def draw_center(self, frame, r, pal, theme, phase, t):
        cx, cy = frame.shape[1]//2, frame.shape[0]//2
        for i in range(3):
            cv2.circle(frame, (cx, cy), r - i*20, pal[1], int(theme.line_weight))
        cv2.line(frame, (cx-r-20, cy), (cx+r+20, cy), pal[2], 2)
        cv2.line(frame, (cx, cy-r-20), (cx, cy+r+20), pal[2], 2)

class StyleMangaLayout:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        frame[:, :] = (240, 240, 240)
        
        # 1. Background Speed Lines (Always moving)
        cx, cy = w // 2, h // 2
        for i in range(0, 60):
            a = i * np.pi / 30 + t * 0.2
            l = 800 + 400 * intensity
            cv2.line(frame, (cx, cy), (int(cx + l*np.cos(a)), int(cy + l*np.sin(a))), (200, 200, 200), 1)

        # 2. Dynamic Panels (Sliding logic)
        slide = int(t * 100) % w
        p_w = w // 2 - 10
        # Main Panel
        cv2.rectangle(frame, (10 - slide, 10), (p_w - slide, h - 10), (0, 0, 0), 4)
        cv2.rectangle(frame, (p_w + 10 - slide, 10), (w + p_w - slide, h - 10), (0, 0, 0), 4)
        cv2.rectangle(frame, (w + 10 - slide, 10), (w + p_w - slide, h - 10), (0, 0, 0), 4)
        
        # 3. Floating Onomatopoeia (ドドド)
        if pb > 0.8:
            text = "ドドド" if t % 2 < 1 else "バァン！"
            cv2.putText(frame, text, (cx - 100, cy + 50), cv2.FONT_HERSHEY_TRIPLEX, 3 * pb, (0, 0, 0), 10)

    def draw_center(self, frame, r, pal, theme, phase, t):
        pass

class StyleActionSilhouette:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        # 1. High Speed Background
        c1, c2 = np.array(pal[1]) * 0.1, np.array(pal[2]) * 0.2
        for y in range(h): frame[y, :] = (c1 * (1 - y/h) + c2 * (y/h)).astype(np.uint8)
        
        # 2. Impact Flash & Speed Lines
        for i in range(15):
            np.random.seed(i)
            sx = (np.random.randint(0, w) - int(t * 3000)) % (w + 800) - 400
            sy = np.random.randint(0, h)
            cv2.line(frame, (int(sx), sy), (int(sx + 600 * intensity), sy), (255, 255, 255), 2)

        # 3. Action Sequence (Flicker / Impact)
        cx, cy = w // 2, h // 2
        # Dynamic Camera (Zoom effect)
        zoom = 1.0 + 0.3 * pb
        # Draw Slash / Character
        if pb > 0.7:
            # Impact Slash
            cv2.line(frame, (cx - 300, cy - 200), (cx + 300, cy + 200), (255, 255, 255), 20)
            cv2.line(frame, (cx - 320, cy - 180), (cx + 280, cy + 220), pal[2], 5)
        
        # Silhouette with motion blur
        for i in range(3):
            off = i * 20
            color = (10 + i*10, 10 + i*10, 10 + i*10)
            cv2.circle(frame, (int(cx - off), int(cy - 100)), int(40 * zoom), color, -1)
            cv2.line(frame, (int(cx - off), int(cy - 60)), (int(cx - off - 50 * np.sin(t*10)), int(cy + 100)), color, int(30 * zoom))

    def draw_center(self, frame, r, pal, theme, phase, t):
        pass

class StylePachinko: # Replacing StyleGravityBall
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        frame[:, :] = (15, 10, 20)
        
        # 1. Pins (Grid)
        for y in range(100, h, 100):
            off = 50 if (y // 100) % 2 == 0 else 0
            for x in range(100, w, 100):
                px, py = x + off, y
                cv2.circle(frame, (px, py), 3, (100, 100, 150), -1)
                if pb > 0.85: cv2.circle(frame, (px, py), int(5 + 10*pb), pal[2], 1)

        # 2. Falling Balls (Pachinko style)
        for i in range(10):
            np.random.seed(i)
            start_x = np.random.randint(50, w-50)
            fall_t = (t + i * 0.5) % 3.0
            ball_y = int(pow(fall_t, 2) * 300) # Gravity
            # Horizontal bounce
            ball_x = start_x + int(30 * np.sin(fall_t * 10))
            
            if ball_y < h:
                cv2.circle(frame, (ball_x, ball_y), 12, pal[1], -1)
                cv2.circle(frame, (ball_x, ball_y), 14, (255, 255, 255), 1)

    def draw_center(self, frame, r, pal, theme, phase, t):
        pass

class StyleClassic:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        c_bg = [int(c * 0.15) for c in pal[0]]
        frame[:, :] = c_bg
        border = 40
        c_gold = (100, 180, 210) 
        cv2.rectangle(frame, (border, border), (w-border, h-border), c_gold, 2)
        cv2.rectangle(frame, (border+10, border+10), (w-border-10, h-border-10), c_gold, 1)
        for i in range(10 + phase * 5):
            np.random.seed(i * 77)
            x = (np.random.randint(0, w) + int(t * 50)) % w
            y = np.random.randint(border, h - border)
            cv2.circle(frame, (x, y), 5, c_gold, -1)
            cv2.line(frame, (x+5, y), (x+5, y-30), c_gold, 2)
            if i % 3 == 0:
                cv2.line(frame, (x+5, y-30), (x+15, y-20), c_gold, 2)

    def draw_center(self, frame, r, pal, theme, phase, t):
        cx, cy = frame.shape[1]//2, frame.shape[0]//2
        pts = np.array([[cx-20, cy+40], [cx+20, cy+40], [cx+40, cy-20], [cx, cy-40], [cx-40, cy-20]], np.int32)
        cv2.polylines(frame, [pts], True, (100, 180, 210), 2)
        cv2.circle(frame, (cx, cy), r, (100, 180, 210), 1)

class StyleDarkFantasy:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        frame[:, :] = (5, 0, 10) 
        cx, cy = w//2, h//2
        r_base = int(200 + 100 * np.sin(t * 0.5))
        cv2.circle(frame, (cx, cy), r_base, (40, 20, 80), 2, cv2.LINE_AA)
        for i in range(3):
            a = t + i * 2 * np.pi / 3
            cv2.line(frame, (cx, cy), (int(cx + r_base * np.cos(a)), int(cy + r_base * np.sin(a))), (60, 30, 100), 1)
        for i in range(40 + phase * 20):
            np.random.seed(i * 13)
            px = np.random.randint(0, w)
            py = (np.random.randint(0, h) - int(t * 100)) % h
            size = np.random.randint(1, 4)
            c_ember = (20, 20, 200) if np.random.random() > 0.5 else (80, 40, 150)
            cv2.circle(frame, (px, py), size, c_ember, -1)
        if pb > 0.8:
            overlay = frame.copy()
            cv2.circle(overlay, (cx, cy), int(r_base * 1.5), (0, 0, 0), -1)
            cv2.addWeighted(overlay, 0.3 * intensity, frame, 0.7, 0, dst=frame)

    def draw_center(self, frame, r, pal, theme, phase, t):
        cx, cy = frame.shape[1]//2, frame.shape[0]//2
        for i in range(8):
            a = i * np.pi / 4 + t
            cv2.putText(frame, "V", (int(cx + r * np.cos(a)), int(cy + r * np.sin(a))), 
                        cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 0.5, (100, 50, 255), 1)
        cv2.circle(frame, (cx, cy), r, (150, 50, 200), 2)

class StyleCyberPunk:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        frame[:, :] = (20, 10, 10)
        # 1. Digital Grid
        for i in range(0, w, 40): cv2.line(frame, (i, 0), (i, h), (40, 20, 40), 1)
        for i in range(0, h, 40): cv2.line(frame, (0, i), (w, i), (40, 20, 40), 1)
        # 2. Scanning Bars
        sy = int(t * 200) % h
        cv2.line(frame, (0, sy), (w, sy), (100, 255, 255), 2)
        # 3. Random Tech Boxes
        for i in range(int(5 * intensity)):
            np.random.seed(i + int(t * 5))
            x, y = np.random.randint(0, w), np.random.randint(0, h)
            cv2.rectangle(frame, (x, y), (x+50, y+50), (255, 0, 255), 1)
            cv2.putText(frame, "SYSTEM_LINK", (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

    def draw_center(self, frame, r, pal, theme, phase, t):
        cx, cy = frame.shape[1]//2, frame.shape[0]//2
        cv2.rectangle(frame, (cx-r, cy-r), (cx+r, cy+r), (0, 255, 255), 2)
        cv2.circle(frame, (cx, cy), int(r*0.5), (255, 0, 255), -1)

class StyleLofiChill:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        frame[:, :] = (180, 160, 160) # Warm sepia
        # 1. Dust & Scratches
        for _ in range(int(10 * intensity)):
            x, y = np.random.randint(0, w), np.random.randint(0, h)
            cv2.circle(frame, (x, y), 1, (100, 100, 100), -1)
        # 2. Spinning Record Shadow
        cx, cy = w-200, h-200
        cv2.circle(frame, (cx, cy), 150, (50, 50, 50), -1)
        cv2.circle(frame, (cx, cy), 155, (200, 180, 180), 2)
        # 3. Soft Floating Circles
        for i in range(5):
            np.random.seed(i)
            ox, oy = int(100 * np.cos(t*0.5 + i)), int(100 * np.sin(t*0.4 + i))
            cv2.circle(frame, (w//2 + ox, h//2 + oy), 100, (220, 200, 200), -1)

    def draw_center(self, frame, r, pal, theme, phase, t):
        pass

class StyleHeavyMetal:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        frame[:, :] = (10, 10, 10)
        # 1. Jagged Shards
        for i in range(10 + int(20 * pb)):
            np.random.seed(i + int(t * 10))
            pts = np.array([[np.random.randint(0, w), np.random.randint(0, h)] for _ in range(3)], np.int32)
            cv2.fillPoly(frame, [pts], (40, 40, 120) if np.random.random() > 0.5 else (20, 20, 60))
        # 2. Fire Sparks
        for i in range(50):
            np.random.seed(i * 12)
            sx = np.random.randint(0, w)
            sy = (np.random.randint(0, h) - int(t * 800)) % h
            cv2.line(frame, (sx, sy), (sx, sy+20), (50, 100, 255), 2) # Blue fire sparks
        # 3. Visual Shake is handled by Camera, but we add static noise
        noise = np.random.randint(0, 50, frame.shape, dtype=np.uint8)
        cv2.add(frame, noise, dst=frame)

    def draw_center(self, frame, r, pal, theme, phase, t):
        cx, cy = frame.shape[1]//2, frame.shape[0]//2
        cv2.polylines(frame, [np.array([[cx-r, cy], [cx, cy-r], [cx+r, cy], [cx, cy+r]], np.int32)], True, (100, 150, 255), 4)

class StyleSynthWave:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        # 1. Gradient Sunset
        for y in range(h):
            c = (255 * (y/h), 0, 255 * (1 - y/h)) # Pink to Blue
            frame[y, :] = [int(x * 0.3) for x in c]
        # 2. Perspected Grid
        cx, cy = w//2, h//2
        for i in range(-10, 11):
            cv2.line(frame, (cx + i * 100, cy), (cx + i * 1000, h), (255, 0, 255), 1)
        for i in range(10):
            gy = cy + int(pow(i/10, 2) * (h - cy))
            cv2.line(frame, (0, gy), (w, gy), (255, 0, 255), 1)
        # 3. Big Sun
        sun_r = 150 + int(20 * pb)
        cv2.circle(frame, (cx, cy - 50), sun_r, (0, 100, 255), -1)
        for i in range(5):
            sy = cy - 50 + 40 * i
            cv2.line(frame, (cx-sun_r, sy), (cx+sun_r, sy), (20, 10, 10), 4)

    def draw_center(self, frame, r, pal, theme, phase, t):
        pass

class StyleGravityBall:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        frame[:, :] = [int(c * 0.1) for c in pal[0]]
        bar_y1, bar_y2 = h // 2 + 40, h // 2 + 80
        cv2.line(frame, (0, bar_y1), (w, bar_y1), (100, 100, 100), 2)
        cv2.line(frame, (0, bar_y2), (w, bar_y2), (100, 100, 100), 2)
        speed = 300
        ball_x = int(t * speed) % (w + 100) - 50
        jump_intensity = 1.0 + 2.0 * pb
        bounce_y = abs(np.sin(t * 8)) * 100 * jump_intensity
        ball_y = bar_y1 - 30 - int(bounce_y)
        for i in range(5):
            np.random.seed(i)
            ox = (i * 300) % (w + 200) - 100
            cv2.rectangle(frame, (ox, bar_y1 - 40), (ox + 20, bar_y1), (150, 150, 150), -1)
            if abs(ball_x - ox) < 30 and bounce_y < 10:
                 cv2.circle(frame, (ox + 10, bar_y1 - 60), 20, pal[2], -1)
        cv2.circle(frame, (ball_x, ball_y), 25, pal[1], -1)
        cv2.circle(frame, (ball_x, ball_y), 27, (255, 255, 255), 2)

    def draw_center(self, frame, r, pal, theme, phase, t):
        pass

class StyleSlopeRunner:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        frame[:, :] = (20, 20, 30)
        pts_slope = np.array([[0, h], [w, h], [cx + 100, cy], [cx - 100, cy]], np.int32)
        cv2.fillPoly(frame, [pts_slope], (40, 40, 60))
        for i in range(-5, 6):
            offset = (t * 1000 + i * 200) % 2000
            cv2.line(frame, (cx, cy), (int(cx + i * 400), h), (80, 80, 120), 1)
        shake = int(10 * pb * np.random.randn())
        bx, by = cx, h - 200 + shake
        br = int(40 + 10 * pb)
        for i in range(5):
            cv2.circle(frame, (bx, by + i * 20), br - i * 5, (60, 60, 100), -1)
        cv2.circle(frame, (bx, by), br, pal[1], -1)
        cv2.circle(frame, (bx, by), br + 2, (255, 255, 255), 2)

    def draw_center(self, frame, r, pal, theme, phase, t):
        pass

class StyleTypography:
    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        frame[:, :] = (20, 20, 20)
        np.random.seed(42)
        for i in range(15):
            x, y = np.random.randint(0, w), np.random.randint(0, h)
            cv2.putText(frame, "TYPO", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1)
        cv2.circle(frame, (w//2, h//2), int(100 + 100*pb), (30, 30, 30), -1)

    def draw_center(self, frame, r, pal, theme, phase, t):
        pass

class StyleGeoVectorGrid:
    suppress_center_circle = True

    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        # Dark grid background
        frame[:, :] = [int(c * 0.08) for c in pal[0]]
        
        # Grid spacing
        grid_size = 80
        
        # Horizontal & Vertical sliding speed based on time and melody
        shift_x = int((t * 40) % grid_size)
        shift_y = int((t * 20) % grid_size)
        
        # Draw the thin background grid
        grid_color = [int(c * 0.2) for c in pal[1]]
        line_w = 1
        
        for x in range(shift_x - grid_size, w + grid_size, grid_size):
            cv2.line(frame, (x, 0), (x, h), grid_color, line_w)
            # Intersection dots
            for y in range(shift_y - grid_size, h + grid_size, grid_size):
                if (x + y) % (grid_size * 2) == 0:
                    cv2.circle(frame, (x, y), 2, [int(c * 0.4) for c in pal[2]], -1)

        for y in range(shift_y - grid_size, h + grid_size, grid_size):
            cv2.line(frame, (0, y), (w, y), grid_color, line_w)

        # Draw scattered vector elements
        # Seed by position so they stay at their grid positions but animate locally
        cols = w // grid_size + 2
        rows = h // grid_size + 2
        
        for c in range(cols):
            for r in range(rows):
                np.random.seed(c * 97 + r * 13)
                # Sparsely distribute elements (only 25% of grid slots have elements)
                if np.random.random() > 0.25:
                    continue
                
                # Symmetrical grid placement with parallax
                gx = c * grid_size - grid_size // 2 + shift_x
                gy = r * grid_size - grid_size // 2 + shift_y
                
                if gx < -50 or gx > w + 50 or gy < -50 or gy > h + 50:
                    continue
                
                elem_type = np.random.randint(0, 7)
                elem_color = pal[2] if np.random.random() > 0.5 else pal[1]
                
                # Active pop on beats
                beat_scale = 1.0 + 0.3 * pb if pb > 0.8 else 1.0
                size = int(grid_size * 0.35 * beat_scale)
                
                # Smooth rotation
                rot_speed = (np.random.random() - 0.5) * 4
                angle = t * rot_speed + np.random.random() * 2 * np.pi
                
                if elem_type == 0:
                    # Dot Array (e.g. 3x3 dots)
                    spacing = max(2, size // 2)
                    dot_color = [int(x * (0.6 + 0.4 * pb)) for x in elem_color]
                    for dx in [-spacing, 0, spacing]:
                        for dy in [-spacing, 0, spacing]:
                            cv2.circle(frame, (gx + dx, gy + dy), 2, dot_color, -1)
                elif elem_type == 1:
                    # Segmented/Striped Circle
                    num_lines = 4
                    stripe_color = [int(x * 0.8) for x in elem_color]
                    cv2.circle(frame, (gx, gy), size, stripe_color, 1, cv2.LINE_AA)
                    for i in range(-num_lines + 1, num_lines):
                        offset = int((i / num_lines) * size * 0.8)
                        # Rotate offset vector
                        ox = int(offset * np.sin(angle))
                        oy = int(offset * np.cos(angle))
                        half_l = int(np.sqrt(size**2 - offset**2) * 0.9)
                        lx = int(half_l * np.cos(angle))
                        ly = int(-half_l * np.sin(angle))
                        cv2.line(frame, (gx + ox - lx, gy + oy - ly), (gx + ox + lx, gy + oy + ly), stripe_color, 1, cv2.LINE_AA)
                elif elem_type == 2:
                    # Rotating Crosses (x x x or isolated plus)
                    for offset in [-12, 12] if np.random.random() > 0.5 else [0]:
                        cx = gx + offset
                        cy = gy
                        # Draw plus or cross
                        length = int(size * 0.6)
                        p1 = [int(cx + length * np.cos(angle)), int(cy + length * np.sin(angle))]
                        p2 = [int(cx + length * np.cos(angle + np.pi)), int(cy + length * np.sin(angle + np.pi))]
                        p3 = [int(cx + length * np.cos(angle + np.pi/2)), int(cy + length * np.sin(angle + np.pi/2))]
                        p4 = [int(cx + length * np.cos(angle - np.pi/2)), int(cy + length * np.sin(angle - np.pi/2))]
                        cv2.line(frame, (p1[0], p1[1]), (p2[0], p2[1]), elem_color, 2, cv2.LINE_AA)
                        cv2.line(frame, (p3[0], p3[1]), (p4[0], p4[1]), elem_color, 2, cv2.LINE_AA)
                elif elem_type == 3:
                    # Zigzag line
                    pts = []
                    segments = 3
                    step = size // segments
                    for i in range(segments + 1):
                        px = gx - size + i * step * 2
                        py = gy + (size // 3 if i % 2 == 0 else -size // 3)
                        # Rotate point around center
                        rx = int(gx + (px - gx) * np.cos(angle) - (py - gy) * np.sin(angle))
                        ry = int(gy + (px - gx) * np.sin(angle) + (py - gy) * np.cos(angle))
                        pts.append([rx, ry])
                    cv2.polylines(frame, [np.array(pts, np.int32)], False, elem_color, 2, cv2.LINE_AA)
                elif elem_type == 4:
                    # Rotating Concentric Dial
                    cv2.circle(frame, (gx, gy), size, elem_color, 1, cv2.LINE_AA)
                    cv2.circle(frame, (gx, gy), size - 6, [int(c*0.5) for c in elem_color], 1, cv2.LINE_AA)
                    # Dial line
                    dx = int(gx + size * np.cos(angle * 1.5))
                    dy = int(gy + size * np.sin(angle * 1.5))
                    cv2.line(frame, (gx, gy), (dx, dy), elem_color, 2, cv2.LINE_AA)
                    cv2.circle(frame, (gx, gy), 3, elem_color, -1)
                elif elem_type == 5:
                    # Triangle
                    pts = []
                    for i in range(3):
                        a = angle + i * 2 * np.pi / 3
                        pts.append([int(gx + size * np.cos(a)), int(gy + size * np.sin(a))])
                    cv2.polylines(frame, [np.array(pts, np.int32)], True, elem_color, 2, cv2.LINE_AA)
                elif elem_type == 6:
                    # Diamond
                    pts = []
                    for i in range(4):
                        a = angle + i * np.pi / 2
                        pts.append([int(gx + size * np.cos(a)), int(gy + size * np.sin(a))])
                    cv2.polylines(frame, [np.array(pts, np.int32)], True, elem_color, 1 if np.random.random() > 0.5 else 2, cv2.LINE_AA)

    def draw_center(self, frame, r, pal, theme, phase, t):
        # High tech clean circle outline in center
        cx, cy = frame.shape[1] // 2, frame.shape[0] // 2
        cv2.circle(frame, (cx, cy), 15, pal[2], 2, cv2.LINE_AA)
        cv2.line(frame, (cx - 25, cy), (cx + 25, cy), pal[2], 1)
        cv2.line(frame, (cx, cy - 25), (cx, cy + 25), pal[2], 1)

class StyleGeoNeonTunnel:
    suppress_center_circle = True

    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        # Very deep dark purple/black background
        bg_col = [int(c * 0.05) for c in pal[0]]
        frame[:, :] = bg_col

        cx, cy = w // 2, h // 2
        
        # 10 layers in our concentric 3D tunnel
        num_layers = 10
        base_speed = 0.5 + 0.8 * pb  # Accelerates on beat
        
        for i in range(num_layers):
            # Each layer is offset in time to create infinite zoom-in depth
            layer_t = (t * base_speed + i * (1.0 / num_layers)) % 1.0
            
            # Non-linear scale for pseudo-3D perspective projection
            scale = 0.01 + pow(layer_t, 3.0) * 8.0
            r_outer = int(120 * scale)
            
            if r_outer < 5 or r_outer > w:
                continue
            
            # Twisted rotation angle down the tunnel
            twist = t * 0.4 + i * 0.15
            
            # Star shape with 5 or 6 points
            num_points = 5
            
            # Rainbow/Neon glow channels using RGB offset (Chromatic Aberration)
            # We split the colors manually into offset layers to make it look hyper-premium!
            shift = int(2 + 6 * scale * intensity)
            
            # Coordinates for outer & inner star points
            pts_r, pts_b, pts_g = [], [], []
            r_inner = int(r_outer * 0.4)
            
            for p in range(num_points * 2):
                angle = twist + p * np.pi / num_points
                r_curr = r_outer if p % 2 == 0 else r_inner
                
                px = cx + r_curr * np.cos(angle)
                py = cy + r_curr * np.sin(angle)
                
                pts_g.append([int(px), int(py)])
                pts_r.append([int(px + shift), int(py)])
                pts_b.append([int(px - shift), int(py)])
            
            # Thickness increases as portals get closer (zoom scale)
            thickness = max(1, int((1 + 3 * scale) * theme.line_weight * 0.5))
            
            # Custom neon colors from palette
            c_red = (50, 50, 255)     # Neon red
            c_blue = (255, 180, 50)   # Neon blue
            c_green = (100, 255, 100) # Neon green core
            
            # Blending channels to frame
            # First, draw cyan/magenta glow
            cv2.polylines(frame, [np.array(pts_r, np.int32)], True, c_red, thickness + 2, cv2.LINE_AA)
            cv2.polylines(frame, [np.array(pts_b, np.int32)], True, c_blue, thickness + 2, cv2.LINE_AA)
            # Bright core
            cv2.polylines(frame, [np.array(pts_g, np.int32)], True, c_green, thickness, cv2.LINE_AA)
            
            # Sub-elements along the lines
            if i % 3 == 0:
                for pt in pts_g[::2]:
                    cv2.circle(frame, (pt[0], pt[1]), thickness + 2, (255, 255, 255), -1)

    def draw_center(self, frame, r, pal, theme, phase, t):
        pass

class StyleGeoMathematicalSacred:
    suppress_center_circle = True

    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        frame[:, :] = [int(c * 0.08) for c in pal[0]]
        
        cx, cy = w // 2, h // 2
        
        # Draw elegant sacred geometry circles & intersecting grids
        # 1. Concentric thin geometric rings
        c_lines = [int(x * 0.4) for x in pal[1]]
        c_lines_bright = [int(x * (0.6 + 0.4 * pb)) for x in pal[2]]
        
        r_base = int(120 + 80 * np.sin(t * 0.5))
        
        # Intersecting circles (Sacred Geometry Flower of Life style)
        # Draw 6 outer circles centered on the rim of the base circle
        num_circles = 6 + (int(phase) * 2) # More complexity in later sections
        angle_offset = t * 0.15
        
        # Pulsing radius driven by sub-bass
        pulse_r = r_base + int(30 * se)
        
        cv2.circle(frame, (cx, cy), pulse_r, c_lines, 1, cv2.LINE_AA)
        
        for i in range(num_circles):
            a = angle_offset + i * 2 * np.pi / num_circles
            ox = int(cx + pulse_r * np.cos(a))
            oy = int(cy + pulse_r * np.sin(a))
            
            # Outer overlapping circles
            cv2.circle(frame, (ox, oy), pulse_r, c_lines, 1, cv2.LINE_AA)
            
            # Lines connecting outer circle centers
            ox_next = int(cx + pulse_r * np.cos(a + 2 * np.pi / num_circles))
            oy_next = int(cy + pulse_r * np.sin(a + 2 * np.pi / num_circles))
            cv2.line(frame, (ox, oy), (ox_next, oy_next), c_lines, 1, cv2.LINE_AA)
            cv2.line(frame, (cx, cy), (ox, oy), c_lines, 1, cv2.LINE_AA)
            
        # 2. Draw rotating mathematical spirograph curve in center (Rose Curve)
        pts_spiro = []
        k = 4 + (2 if se > 0.6 else 0) # Leaf count changes on beat energy
        a_max = pulse_r * 1.5
        
        # Completion percentage rises and falls with melody envelope
        max_theta = 2 * np.pi * (0.5 + 0.5 * hm)
        steps = 120
        
        for s in range(steps):
            theta = (s / steps) * max_theta
            r_spiro = a_max * np.sin(k * theta)
            
            # Spiro rotation
            rot_theta = theta + t * 0.5
            sx = int(cx + r_spiro * np.cos(rot_theta))
            sy = int(cy + r_spiro * np.sin(rot_theta))
            pts_spiro.append([sx, sy])
            
        if len(pts_spiro) > 1:
            cv2.polylines(frame, [np.array(pts_spiro, np.int32)], False, c_lines_bright, int(theme.line_weight), cv2.LINE_AA)

        # Concentric square frame
        border = 50
        cv2.rectangle(frame, (border, border), (w - border, h - border), [int(c*0.3) for c in pal[1]], 1, cv2.LINE_AA)
        
    def draw_center(self, frame, r, pal, theme, phase, t):
        # Draw central interlocking triangles/hexagram
        cx, cy = frame.shape[1] // 2, frame.shape[0] // 2
        c_accent = pal[2]
        
        # Triangle 1
        pts1 = []
        for i in range(3):
            a = t * 0.3 + i * 2 * np.pi / 3
            pts1.append([int(cx + 40 * np.cos(a)), int(cy + 40 * np.sin(a))])
        cv2.polylines(frame, [np.array(pts1, np.int32)], True, c_accent, 2, cv2.LINE_AA)
        
        # Triangle 2 (inverted)
        pts2 = []
        for i in range(3):
            a = t * 0.3 + np.pi + i * 2 * np.pi / 3
            pts2.append([int(cx + 40 * np.cos(a)), int(cy + 40 * np.sin(a))])
        cv2.polylines(frame, [np.array(pts2, np.int32)], True, c_accent, 2, cv2.LINE_AA)

class StyleGeoKaleidoscope:
    suppress_center_circle = True

    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        frame[:, :] = [int(c * 0.06) for c in pal[0]]
        
        cx, cy = w // 2, h // 2
        c_tech = pal[1]
        c_bright = pal[2]
        
        # Tech Kaleidoscope drawing
        # We draw elements at radial polar coordinates and repeat them 8 times (8-fold symmetry)
        symmetry_n = 8
        
        # Orbiting dashed rings
        for r_ring in [100, 180, 260]:
            rot_dir = 1 if r_ring % 80 == 0 else -1
            angle_offset = t * 0.4 * rot_dir
            
            # Dashed arc ring
            num_dashes = 16
            for d in range(num_dashes):
                a_start = angle_offset + d * 2 * np.pi / num_dashes
                a_end = a_start + np.pi / num_dashes
                
                # Draw lines connecting arcs
                steps = 6
                pts_arc = []
                for s in range(steps):
                    a_step = a_start + (s / (steps-1)) * (a_end - a_start)
                    pts_arc.append([int(cx + r_ring * np.cos(a_step)), int(cy + r_ring * np.sin(a_step))])
                
                cv2.polylines(frame, [np.array(pts_arc, np.int32)], False, [int(c*0.5) for c in c_tech], 1, cv2.LINE_AA)

        # Draw tech nodes with 8-fold symmetry
        for sym in range(symmetry_n):
            angle = sym * 2 * np.pi / symmetry_n + t * 0.1
            
            # Radiating tech line
            line_len = int(80 + 120 * intensity)
            lx1 = int(cx + 60 * np.cos(angle))
            ly1 = int(cy + 60 * np.sin(angle))
            lx2 = int(cx + (60 + line_len) * np.cos(angle))
            ly2 = int(cy + (60 + line_len) * np.sin(angle))
            cv2.line(frame, (lx1, ly1), (lx2, ly2), [int(c*0.6) for c in c_tech], 1, cv2.LINE_AA)
            
            # Outer wiggling tech box/plus
            bx = int(cx + (140 + 60 * np.sin(t * 2)) * np.cos(angle))
            by = int(cy + (140 + 60 * np.sin(t * 2)) * np.sin(angle))
            
            # Symmetrical dots
            cv2.circle(frame, (bx, by), 3, c_bright, -1)
            
            # Crosshairs at the outer dots
            cv2.line(frame, (bx - 8, by), (bx + 8, by), c_tech, 1, cv2.LINE_AA)
            cv2.line(frame, (bx, by - 8), (bx, by + 8), c_tech, 1, cv2.LINE_AA)
            
            # Orbiting square grids
            sq_x = int(cx + 220 * np.cos(angle - t*0.2))
            sq_y = int(cy + 220 * np.sin(angle - t*0.2))
            # Tech squares
            sz = int(6 + 10 * pb) # expand on beat
            cv2.rectangle(frame, (sq_x - sz, sq_y - sz), (sq_x + sz, sq_y + sz), c_bright, 1, cv2.LINE_AA)

        # Burst ripple circles expanding outward on beats
        if pb > 0.8:
            ripple_r = int(((t * 400) % 300) + 50)
            cv2.circle(frame, (cx, cy), ripple_r, c_bright, 1, cv2.LINE_AA)

    def draw_center(self, frame, r, pal, theme, phase, t):
        # Kaleidoscope highly-detailed central tech core
        cx, cy = frame.shape[1] // 2, frame.shape[0] // 2
        c_accent = pal[2]
        
        cv2.circle(frame, (cx, cy), 35, c_accent, 1, cv2.LINE_AA)
        
        # 8 radial ticks
        for i in range(8):
            a = i * np.pi / 4 + t * 0.3
            cv2.line(frame, 
                     (int(cx + 25 * np.cos(a)), int(cy + 25 * np.sin(a))), 
                     (int(cx + 35 * np.cos(a)), int(cy + 35 * np.sin(a))), c_accent, 2, cv2.LINE_AA)
        
        cv2.circle(frame, (cx, cy), 8, c_accent, -1)

class StyleGeoPerspectiveTunnel:
    suppress_center_circle = True

    def draw(self, frame, t, pal, intensity, pb, hm, se, mel_p, mel_e, mode, phase, theme):
        h, w = frame.shape[:2]
        
        # Architectural high-contrast cream/monochrome palette
        c_cream = (220, 230, 240)    # Soft cream/concrete light color
        c_shadow = (45, 45, 55)      # Concrete dark shadow color
        
        # Background is deep center shadow (vanishing point)
        frame[:, :] = c_shadow
        
        cx, cy = w // 2, h // 2
        
        # Camera roll (rotation around depth axis) mapped to melody flow
        roll_angle = np.sin(t * 0.2) * 0.15
        
        # Zoom portals: 8 portals in space
        num_portals = 8
        base_speed = 0.4 + 0.6 * pb # accelerate on beats
        
        # Portal structures (nested rings, with shaded wall spaces between consecutive rings)
        portals_geom = []
        for i in range(num_portals + 1):
            # Non-linear spacing for 3D perspective projection
            z_pos = (t * base_speed + i * (1.0 / num_portals)) % 1.05
            
            # Proportional scale
            scale = 0.05 + pow(z_pos, 2.5) * 6.5
            
            pw = int(w * 0.18 * scale)
            ph = int(h * 0.18 * scale)
            
            # Corner points with camera roll rotation
            corners = []
            for dx, dy in [(-pw, -ph), (pw, -ph), (pw, ph), (-pw, ph)]:
                # Rotate corner around center
                rx = int(cx + dx * np.cos(roll_angle) - dy * np.sin(roll_angle))
                ry = int(cy + dx * np.sin(roll_angle) + dy * np.cos(roll_angle))
                corners.append((rx, ry))
                
            portals_geom.append((corners, scale))
            
        # Draw solid walls between portals from back to front (painter's algorithm)
        portals_geom.sort(key=lambda x: x[1])
        
        for k in range(len(portals_geom) - 1):
            corners_back, scale_back = portals_geom[k]
            corners_front, scale_front = portals_geom[k+1]
            
            if scale_front < scale_back or scale_front > 10.0:
                continue
            
            # Wall segments: 4 walls (Top, Right, Bottom, Left)
            for side in range(4):
                p_back1 = corners_back[side]
                p_back2 = corners_back[(side + 1) % 4]
                p_front1 = corners_front[side]
                p_front2 = corners_front[(side + 1) % 4]
                
                wall_poly = np.array([p_back1, p_back2, p_front2, p_front1], np.int32)
                
                # Concrete shading logic:
                if side == 0:     # Top wall (ceiling light)
                    shade_val = 0.6 + 0.35 * scale_front
                elif side == 2:   # Bottom wall (least light)
                    shade_val = 0.2 + 0.25 * scale_front
                else:             # Left/Right walls
                    shade_val = 0.4 + 0.3 * scale_front
                    
                shade_val = min(1.0, max(0.0, shade_val))
                
                b = int(c_shadow[0] * (1 - shade_val) + c_cream[0] * shade_val)
                g = int(c_shadow[1] * (1 - shade_val) + c_cream[1] * shade_val)
                r = int(c_shadow[2] * (1 - shade_val) + c_cream[2] * shade_val)
                
                cv2.fillPoly(frame, [wall_poly], (b, g, r))
                
                # Window stripes
                if int(scale_front * 1.5) % 2 == 0:
                    stripe_poly = np.array([
                        [int(p_back1[0]*0.4 + p_front1[0]*0.6), int(p_back1[1]*0.4 + p_front1[1]*0.6)],
                        [int(p_back2[0]*0.4 + p_front2[0]*0.6), int(p_back2[1]*0.4 + p_front2[1]*0.6)],
                        [int(p_back2[0]*0.25 + p_front2[0]*0.75), int(p_back2[1]*0.25 + p_front2[1]*0.75)],
                        [int(p_back1[0]*0.25 + p_front1[0]*0.75), int(p_back1[1]*0.25 + p_front1[1]*0.75)]
                    ], np.int32)
                    cv2.fillPoly(frame, [stripe_poly], [int(c*0.7) for c in (b, g, r)])

            # Draw the clean square lines separating portal rings
            cv2.polylines(frame, [np.array(corners_front, np.int32)], True, c_shadow, 2, cv2.LINE_AA)

        # Edge Vignette Shadow
        k_x, k_y = cv2.getGaussianKernel(w, w/2.2), cv2.getGaussianKernel(h, h/2.2)
        mask = (k_y * k_x.T) / (k_y * k_x.T).max()
        mask = 0.3 + 0.7 * mask
        for i in range(3):
            frame[:, :, i] = (frame[:, :, i] * mask).astype(np.uint8)

    def draw_center(self, frame, r, pal, theme, phase, t):
        pass
