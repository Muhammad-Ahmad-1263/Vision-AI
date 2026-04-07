"""
VisionAI — Real-Time Object Detection
======================================
Uses YOLOv8 (Ultralytics) + OpenCV + Pygame
Author  : (your name here)
License : MIT
"""

import sys
import pygame
from detector import Detector
from ui import UI


def main():
    pygame.init()
    screen = pygame.display.set_mode((1280, 720), pygame.RESIZABLE)
    pygame.display.set_caption("VisionAI — Real-Time Object Detection")
    clock = pygame.time.Clock()

    print("[VisionAI] Loading YOLOv8 model...")
    detector = Detector(model_size="n")   # 'n'=nano (fast), 's'=small, 'm'=medium
    ui = UI(screen, detector)

    print("[VisionAI] Starting webcam...")
    detector.start()

    print("[VisionAI] Running. Press Q or ESC to quit, S to save screenshot.")

    running = True
    while running:
        dt = clock.tick(60)
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            if event.type == pygame.VIDEORESIZE:
                screen = pygame.display.set_mode(event.size, pygame.RESIZABLE)
                ui.screen = screen
            if event.type == pygame.KEYDOWN:
                if event.key in (pygame.K_ESCAPE, pygame.K_q):
                    running = False
                if event.key == pygame.K_s:
                    ui.save_screenshot()
                if event.key == pygame.K_SPACE:
                    detector.paused = not detector.paused
                if event.key == pygame.K_c:
                    detector.confidence = min(0.95, detector.confidence + 0.05)
                if event.key == pygame.K_v:
                    detector.confidence = max(0.10, detector.confidence - 0.05)

        ui.render(clock.get_fps())
        pygame.display.flip()

    detector.stop()
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
