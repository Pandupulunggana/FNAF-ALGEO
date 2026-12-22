import os
import sys
import time

SELFTEST = "--selftest" in sys.argv
if SELFTEST:
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import numpy as np
import pygame
import panorama_core as pc

METHODS = ["matrix", "quaternion", "rotor", "closed"]


def hit_button(x, y, psi, f, naive=False):
    if naive:
        u, v = x + (pc.U0 + f * psi - pc.CX), y
    else:
        u, v = pc.forward_closed(x, y, psi, f)
    for name, (u0, v0, u1, v1) in pc.BUTTONS.items():
        if u0 <= u < u1 and v0 <= v < v1:
            return name
    return None


def main():
    pygame.init()
    screen = pygame.display.set_mode((pc.W, pc.H))
    pygame.display.set_caption("Panoramic office view demo")
    font = pygame.font.SysFont("serif", 20)
    src = pc.make_office()
    f, psi, mi, naive, stride = 800.0, 0.0, 2, False, 2
    rays = pc.make_rays(f, stride=stride)
    base_cache = {}
    message, message_until = "", 0.0
    clock = pygame.time.Clock()
    frames = 0
    running = True
    while running:
        dt = clock.tick(60) / 1000.0
        mx, my = pygame.mouse.get_pos()
        edge = 0.22 * pc.W
        if SELFTEST:
            pass
        elif mx < edge:
            psi -= 1.4 * (edge - mx) / edge * dt
        elif mx > pc.W - edge:
            psi += 1.4 * (mx - (pc.W - edge)) / edge * dt
        lim = pc.pan_limit(f)
        psi = float(np.clip(psi, -lim, lim))
        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    running = False
                elif pygame.K_1 <= e.key <= pygame.K_4:
                    mi = e.key - pygame.K_1
                elif e.key in (pygame.K_LEFTBRACKET, pygame.K_RIGHTBRACKET):
                    f = float(np.clip(f + (100 if e.key == pygame.K_RIGHTBRACKET else -100), 400, 1600))
                    rays = pc.make_rays(f, stride=stride)
                    base_cache.clear()
                elif e.key == pygame.K_n:
                    naive = not naive
                elif e.key == pygame.K_h:
                    stride = 1 if stride == 2 else 2
                    rays = pc.make_rays(f, stride=stride)
                    base_cache.clear()
            elif e.type == pygame.MOUSEBUTTONDOWN and e.button == 1:
                name = hit_button(e.pos[0], e.pos[1], psi, f, naive)
                message = f"{name} button pressed" if name else "no button here"
                message_until = time.time() + 1.0
        shape = (len(range(0, pc.H, stride)), len(range(0, pc.W, stride)))
        if METHODS[mi] == "closed":
            if f not in base_cache:
                xs = rays[0] + pc.CX
                ys = rays[1] + pc.CY
                base_cache[f] = pc.forward_closed(xs, ys, 0.0, f)
            ub, vb = base_cache[f]
            frame = pc.sample(src, ub + f * psi, vb, shape)
        else:
            frame = pc.render(src, rays, f, psi, METHODS[mi], shape=shape)
        surf = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
        if stride != 1:
            surf = pygame.transform.scale(surf, (pc.W, pc.H))
        screen.blit(surf, (0, 0))
        hud = (f"{METHODS[mi]}   f={f:.0f}px   pan={np.degrees(psi):+.1f} deg   "
               f"click test: {'naive' if naive else 'corrected'}   {clock.get_fps():.0f} FPS")
        screen.blit(font.render(hud, True, (255, 255, 255), (0, 0, 0)), (10, pc.H - 30))
        if time.time() < message_until:
            screen.blit(font.render(message, True, (255, 255, 80), (0, 0, 0)), (10, 10))
        pygame.display.flip()
        frames += 1
        if SELFTEST:
            if frames == 3:
                psi = (0.5 * (pc.BUTTONS["left"][0] + pc.BUTTONS["left"][2]) - pc.U0) / f + 0.3
                x, y = pc.inverse_closed(0.5 * (pc.BUTTONS["left"][0] + pc.BUTTONS["left"][2]),
                                         0.5 * (pc.BUTTONS["left"][1] + pc.BUTTONS["left"][3]), psi, f)
                pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=(int(round(x)), int(round(y))), button=1))
            if frames == 6:
                pygame.image.save(screen, "selftest.png")
                ok = message == "left button pressed" and hit_button(int(round(x)), int(round(y)), psi, f) == "left"
                print("selftest:", "OK" if ok else "FAILED", "| message =", repr(message))
                running = False
    pygame.quit()


if __name__ == "__main__":
    main()
