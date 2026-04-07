"""
ui.py — Pygame UI: camera feed, bounding boxes, stats dashboard
"""
from __future__ import annotations
import os
import time
import pygame
import numpy as np
from collections import Counter, deque
from detector import Detector

# Colors
BG           = (10,  10,  18)
PANEL_BG     = (16,  14,  24)
PANEL_BORDER = (50,  46,  70)
TEXT         = (210, 205, 225)
TEXT_DIM     = (100,  95, 120)
TEXT_GOLD    = (255, 215,  80)
TEXT_GREEN   = (80,  200, 120)
TEXT_RED     = (220,  70,  70)
TEXT_BLUE    = (100, 160, 255)
ACCENT       = (93,  202, 165)

PANEL_W = 300


class UI:
    def __init__(self, screen: pygame.Surface, detector: Detector):
        self.screen   = screen
        self.detector = detector
        self._init_fonts()
        self._fps_history:  deque = deque(maxlen=60)
        self._det_history:  deque = deque(maxlen=120)  # detection counts over time
        self._screenshot_msg       = ""
        self._screenshot_msg_timer = 0
        self._last_frame_surf: pygame.Surface | None = None

    def _init_fonts(self):
        pygame.font.init()
        self.font_sm  = pygame.font.SysFont("consolas,monospace", 13)
        self.font_md  = pygame.font.SysFont("consolas,monospace", 16)
        self.font_lg  = pygame.font.SysFont("consolas,monospace", 20, bold=True)
        self.font_xl  = pygame.font.SysFont("consolas,monospace", 28, bold=True)

    # ── main render ──────────────────────────────────────────────────────────

    def render(self, fps: float):
        W, H = self.screen.get_size()
        self.screen.fill(BG)

        frame, detections, inf_ms = self.detector.get_state()

        cam_w = W - PANEL_W
        cam_h = H

        # ── camera feed ──
        if frame is not None:
            surf = self._frame_to_surface(frame, cam_w, cam_h)
            self._last_frame_surf = surf
            self.screen.blit(surf, (0, 0))
            self._draw_detections(detections, frame.shape, cam_w, cam_h)
        else:
            self._draw_no_signal(cam_w, cam_h)

        # ── right panel ──
        self._draw_panel(detections, fps, inf_ms, W, H)

        # ── paused overlay ──
        if self.detector.paused:
            self._draw_paused(cam_w, cam_h)

        # ── screenshot message ──
        if self._screenshot_msg_timer > 0:
            self._screenshot_msg_timer -= 1
            s = self.font_lg.render(self._screenshot_msg, True, TEXT_GREEN)
            self.screen.blit(s, (cam_w//2 - s.get_width()//2, H - 50))

        self._fps_history.append(fps)
        self._det_history.append(len(detections))

    # ── camera surface ────────────────────────────────────────────────────────

    def _frame_to_surface(self, frame: np.ndarray,
                          max_w: int, max_h: int) -> pygame.Surface:
        fh, fw = frame.shape[:2]
        scale  = min(max_w / fw, max_h / fh)
        nw, nh = int(fw * scale), int(fh * scale)
        surf   = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        return pygame.transform.scale(surf, (nw, nh))

    def _draw_detections(self, detections, frame_shape,
                          cam_w: int, cam_h: int):
        fh, fw = frame_shape[:2]
        scale  = min(cam_w / fw, cam_h / fh)
        ox     = (cam_w - int(fw * scale)) // 2
        oy     = (cam_h - int(fh * scale)) // 2

        for det in detections:
            x1, y1, x2, y2 = det.box
            sx1 = int(x1 * scale) + ox
            sy1 = int(y1 * scale) + oy
            sx2 = int(x2 * scale) + ox
            sy2 = int(y2 * scale) + oy
            c   = det.color

            # bounding box
            pygame.draw.rect(self.screen, c,
                             (sx1, sy1, sx2-sx1, sy2-sy1), 2, border_radius=3)

            # corner accents
            cl = 10
            for (ax, ay, adx, ady) in [
                (sx1, sy1,  cl,  0), (sx1, sy1,   0, cl),
                (sx2, sy1, -cl,  0), (sx2, sy1,   0, cl),
                (sx1, sy2,  cl,  0), (sx1, sy2,   0,-cl),
                (sx2, sy2, -cl,  0), (sx2, sy2,   0,-cl),
            ]:
                pygame.draw.line(self.screen, c,
                                 (ax, ay), (ax+adx, ay+ady), 3)

            # label background + text
            label = f"{det.label}  {det.confidence:.0%}"
            ls    = self.font_sm.render(label, True, (0, 0, 0))
            lw, lh = ls.get_width() + 8, ls.get_height() + 4
            pygame.draw.rect(self.screen, c,
                             (sx1, sy1 - lh, lw, lh), border_radius=3)
            self.screen.blit(ls, (sx1 + 4, sy1 - lh + 2))

    # ── right panel ──────────────────────────────────────────────────────────

    def _draw_panel(self, detections, fps, inf_ms, W, H):
        px = W - PANEL_W
        panel = pygame.Surface((PANEL_W, H))
        panel.fill(PANEL_BG)
        pygame.draw.line(panel, PANEL_BORDER, (0, 0), (0, H), 2)

        y = 0

        def rule():
            nonlocal y
            y += 6
            pygame.draw.line(panel, PANEL_BORDER, (8, y), (PANEL_W-8, y))
            y += 8

        def row(txt, color=TEXT, font=None):
            nonlocal y
            f = font or self.font_sm
            s = f.render(txt, True, color)
            panel.blit(s, (12, y))
            y += s.get_height() + 3

        def row2(label, value, lc=TEXT_DIM, vc=TEXT):
            nonlocal y
            ls = self.font_sm.render(label, True, lc)
            vs = self.font_sm.render(value, True, vc)
            panel.blit(ls, (12, y))
            panel.blit(vs, (PANEL_W - vs.get_width() - 12, y))
            y += ls.get_height() + 4

        # title
        y = 14
        ts = self.font_xl.render("VisionAI", True, TEXT_GOLD)
        panel.blit(ts, (PANEL_W//2 - ts.get_width()//2, y))
        y += ts.get_height() + 4
        sub = self.font_sm.render("Real-Time Object Detection", True, TEXT_DIM)
        panel.blit(sub, (PANEL_W//2 - sub.get_width()//2, y))
        y += sub.get_height() + 8
        rule()

        # live stats
        row("PERFORMANCE", TEXT_DIM)
        row2("FPS",        f"{fps:.1f}",    vc=TEXT_GREEN if fps > 20 else TEXT_RED)
        row2("Inference",  f"{inf_ms:.1f} ms")
        row2("Model",      "YOLOv8n")
        row2("Confidence", f"{self.detector.confidence:.0%}")
        row2("Frame #",    str(self.detector.frame_count))
        rule()

        # detections this frame
        row(f"DETECTED  ({len(detections)})", TEXT_DIM)
        if detections:
            counts = Counter(d.label for d in detections)
            for label, count in sorted(counts.items(), key=lambda x: -x[1])[:10]:
                from detector import CLASS_COLORS
                color = CLASS_COLORS.get(label, TEXT)
                bar_w = int((PANEL_W - 90) * min(count / 5, 1.0))
                pygame.draw.rect(panel, (*color, 80),
                                 (12, y+2, bar_w, 14),
                                 border_radius=2)
                ls = self.font_sm.render(f"{label}", True, color)
                cs = self.font_sm.render(f"x{count}", True, TEXT_DIM)
                panel.blit(ls, (14, y))
                panel.blit(cs, (PANEL_W - cs.get_width() - 12, y))
                y += 18
        else:
            row("  Nothing detected", TEXT_DIM)
        rule()

        # mini detection history graph
        row("DETECTION HISTORY", TEXT_DIM)
        gh = 50
        gw = PANEL_W - 24
        pygame.draw.rect(panel, (25, 22, 38), (12, y, gw, gh), border_radius=4)
        if len(self._det_history) > 1:
            pts = list(self._det_history)
            mx  = max(max(pts), 1)
            step = gw / max(len(pts)-1, 1)
            graph_pts = [
                (12 + i*step, y + gh - int(p/mx * (gh-4)) - 2)
                for i, p in enumerate(pts)
            ]
            if len(graph_pts) >= 2:
                pygame.draw.lines(panel, ACCENT, False, graph_pts, 2)
        y += gh + 8
        rule()

        # controls
        row("CONTROLS", TEXT_DIM)
        for k, v in [("S", "Save screenshot"),
                     ("SPACE", "Pause / Resume"),
                     ("C / V", "Confidence ± 5%"),
                     ("Q / ESC", "Quit")]:
            ks = self.font_sm.render(k, True, TEXT_GOLD)
            vs = self.font_sm.render(v, True, TEXT_DIM)
            panel.blit(ks, (12, y))
            panel.blit(vs, (70, y))
            y += ks.get_height() + 4

        self.screen.blit(panel, (px, 0))

    # ── overlays ─────────────────────────────────────────────────────────────

    def _draw_no_signal(self, w, h):
        s = self.font_xl.render("NO CAMERA SIGNAL", True, TEXT_RED)
        self.screen.blit(s, (w//2 - s.get_width()//2, h//2 - 20))
        s2 = self.font_sm.render("Make sure your webcam is connected", True, TEXT_DIM)
        self.screen.blit(s2, (w//2 - s2.get_width()//2, h//2 + 20))

    def _draw_paused(self, w, h):
        ov = pygame.Surface((w, h), pygame.SRCALPHA)
        ov.fill((0, 0, 0, 100))
        self.screen.blit(ov, (0, 0))
        s = self.font_xl.render("PAUSED", True, TEXT_GOLD)
        self.screen.blit(s, (w//2 - s.get_width()//2, h//2 - 20))

    # ── screenshot ───────────────────────────────────────────────────────────

    def save_screenshot(self):
        os.makedirs("screenshots", exist_ok=True)
        filename = f"screenshots/visionai_{int(time.time())}.png"
        pygame.image.save(self.screen, filename)
        self._screenshot_msg       = f"Saved: {filename}"
        self._screenshot_msg_timer = 120
        print(f"[VisionAI] Screenshot saved: {filename}")
