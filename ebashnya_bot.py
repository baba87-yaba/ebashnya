#!/usr/bin/env python3
"""
Автокликер для eBashnya (Telegram Mini App) - версия 3 (быстрая).

Каждый цикл, в порядке приоритета:
  1. «ЗАБРАТЬ»          -> нажать
  2. «Бой с монстрами»  -> нажать
  3. «СРАЖАТЬСЯ»        -> нажать, только если кнопка яркая (готова)

Как это работает быстро:
  * при старте бот один раз определяет размер кнопок и где находится игра
  * дальше ищет ТОЛЬКО в узкой полосе экрана вокруг игры и только в одном масштабе
  * если окно игры подвинули или изменили - бот сам перенастроится (до 30 сек)

Таймер: через N часов после первого нажатия F6 бот выключает компьютер.

Горячие клавиши:
  F6 - старт/пауза     F7 - выход     F8 - отменить выключение компьютера
Аварийно: резко уведите мышь в левый верхний угол экрана.

Запуск:   py ebashnya_bot.py                  (спросит про таймер)
          py ebashnya_bot.py --shutdown 2     (выключить через 2 часа)
Проверка: py ebashnya_bot.py --test screen.png
"""

import argparse
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyautogui
from pynput import keyboard

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0

# ---------- состояние ----------
running = False
quit_flag = False
shutdown_hours = None   # через сколько часов выключать (None = не выключать)
deadline = None         # момент выключения, ставится при первом F6

# (файл шаблона, пауза после клика, нужна ли проверка яркости)
TARGETS = [
    ("3_claim.png",    1.5, False),   # ЗАБРАТЬ
    ("2_monsters.png", 1.5, False),   # Бой с монстрами
    ("1_fight.png",    3.0, True),    # СРАЖАТЬСЯ (только когда яркая)
]
FULL_SCALES = np.linspace(0.6, 1.6, 21)   # возможные размеры кнопок на экране
REACQUIRE_AFTER = 30.0                    # если 30 сек ничего не видно - перенастройка
BRIGHTNESS_MIN = 0.80                     # яркость кнопки относительно шаблона
GAME_HALF_WIDTH = 320                     # полуширина полосы поиска (в пикселях шаблона)


# ---------- выключение компьютера ----------
def do_shutdown():
    print("\n⏰ Время вышло. Компьютер выключится через 60 секунд.")
    print("   Чтобы отменить, нажмите F8 (или введите в командной строке: shutdown /a)")
    if os.name == "nt":
        subprocess.run(["shutdown", "/s", "/t", "60"])
    else:
        print("   (автовыключение настроено только для Windows)")


def cancel_shutdown():
    if os.name == "nt":
        subprocess.run(["shutdown", "/a"])
        print("Выключение отменено.")


# ---------- горячие клавиши ----------
def on_press(key):
    global running, quit_flag, deadline
    if key == keyboard.Key.f6:
        running = not running
        if running and deadline is None and shutdown_hours:
            deadline = time.time() + shutdown_hours * 3600
            end = time.strftime("%H:%M", time.localtime(deadline))
            print(f"⏱ Таймер запущен: компьютер выключится около {end}")
        print("▶ СТАРТ" if running else "⏸ ПАУЗА")
    elif key == keyboard.Key.f7:
        quit_flag = True
        print("Выход...")
        return False
    elif key == keyboard.Key.f8:
        cancel_shutdown()


# ---------- быстрый поиск кнопок ----------
class Matcher:
    def __init__(self, folder):
        self.color = {}
        self.gray = {}
        for name, _, _ in TARGETS:
            img = cv2.imread(str(Path(folder) / name), cv2.IMREAD_COLOR)
            if img is None:
                sys.exit(f"Не найден шаблон: {Path(folder) / name}")
            self.color[name] = img
            self.gray[name] = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.scale = None      # размер кнопок на этом экране
        self.roi = None        # (x0, x1) - полоса экрана, где находится игра
        self.last_hit = 0.0    # когда последний раз видели любую кнопку
        self.last_acq = 0.0    # когда последний раз перенастраивались

    # -- подготовка кадра: серое изображение + при необходимости перенастройка
    def prepare(self, screen):
        gray = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)
        now = time.time()
        if self.scale is None or (now - self.last_hit > REACQUIRE_AFTER
                                  and now - self.last_acq > REACQUIRE_AFTER):
            self.last_acq = now
            self._acquire(gray)
        return screen, gray

    # -- грубый поиск по всему экрану (в половинном разрешении) + точная доводка
    def _acquire(self, gray):
        H, W = gray.shape
        small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
        sh, sw = small.shape
        cands = []
        for name, tpl in self.gray.items():
            best = None
            for s in FULL_SCALES:
                t = cv2.resize(tpl, None, fx=s * 0.5, fy=s * 0.5,
                               interpolation=cv2.INTER_AREA)
                th, tw = t.shape
                if th < 6 or tw < 6 or th >= sh or tw >= sw:
                    continue
                res = cv2.matchTemplate(small, t, cv2.TM_CCOEFF_NORMED)
                _, score, _, loc = cv2.minMaxLoc(res)
                if best is None or score > best[0]:
                    best = (score, name, s, loc[0] * 2, loc[1] * 2)
            if best and best[0] >= 0.6:
                cands.append(best)

        for score, name, s, x, y in sorted(cands, reverse=True):
            tpl = self.gray[name]
            fine = None
            for s2 in (s * 0.95, s * 0.975, s, s * 1.025, s * 1.05):
                t = cv2.resize(tpl, None, fx=s2, fy=s2, interpolation=cv2.INTER_AREA)
                th, tw = t.shape
                xa, ya = max(0, x - 40), max(0, y - 40)
                sub = gray[ya:y + th + 40, xa:x + tw + 40]
                if th >= sub.shape[0] or tw >= sub.shape[1]:
                    continue
                res = cv2.matchTemplate(sub, t, cv2.TM_CCOEFF_NORMED)
                _, sc, _, loc = cv2.minMaxLoc(res)
                if fine is None or sc > fine[0]:
                    fine = (sc, s2, loc[0] + xa, tw)
            if fine and fine[0] >= 0.7:
                _, s2, fx, tw = fine
                cx = fx + tw / 2
                self.scale = s2
                self.roi = (max(0, int(cx - GAME_HALF_WIDTH * s2)),
                            min(W, int(cx + GAME_HALF_WIDTH * s2)))
                self.last_hit = time.time()
                print(f"[настройка] размер кнопок x{s2:.2f}, "
                      f"игра на экране около x={int(cx)}")
                return

    # -- поиск одной кнопки: dict(x, y, w, h, score, ready) или None
    def find(self, frame, name, threshold, check_bright=False):
        if self.scale is None:
            return None
        screen, gray = frame
        x0, x1 = self.roi
        tpl = self.gray[name]
        t = cv2.resize(tpl, None, fx=self.scale, fy=self.scale,
                       interpolation=cv2.INTER_AREA)
        th, tw = t.shape
        sub = gray[:, x0:x1]
        if th >= sub.shape[0] or tw >= sub.shape[1]:
            return None
        res = cv2.matchTemplate(sub, t, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score < threshold:
            return None

        x, y = loc[0] + x0, loc[1]
        self.last_hit = time.time()
        ready = True
        if check_bright:
            # «СРАЖАТЬСЯ» должна быть такой же яркой, как эталон:
            # тёмная = отдых или окно-попап поверх, значит не готова
            region = screen[y:y + th, x:x + tw]
            ready = region.mean() >= self.color[name].mean() * BRIGHTNESS_MIN
        return dict(x=x, y=y, w=tw, h=th, score=score, ready=ready)


def grab_screen():
    """Скриншот + коэффициент пересчёта пикселей в координаты мыши (HiDPI)."""
    shot = pyautogui.screenshot()
    arr = cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)
    k = pyautogui.size()[0] / arr.shape[1]
    return arr, k


def human_click(x, y):
    pyautogui.moveTo(x, y, duration=random.uniform(0.08, 0.2),
                     tween=pyautogui.easeOutQuad)
    time.sleep(random.uniform(0.02, 0.06))
    pyautogui.click()


# ---------- проверка на готовом скриншоте ----------
def run_test(path, folder, threshold):
    screen = cv2.imread(path, cv2.IMREAD_COLOR)
    if screen is None:
        sys.exit("Не удалось открыть картинку")
    m = Matcher(folder)
    frame = m.prepare(screen)
    for name, _, bright in TARGETS:
        r = m.find(frame, name, threshold, bright)
        if not r:
            print(f"{name:16s} нет")
        else:
            state = "ГОТОВА" if r["ready"] else "тёмная (не готова)"
            print(f"{name:16s} найдено, score={r['score']:.2f}, {state}")


def ask_hours():
    s = input("Через сколько часов выключить компьютер? "
              "(например 2 или 1.5; просто Enter - не выключать): ").strip()
    if not s:
        return None
    try:
        h = float(s.replace(",", "."))
        return h if h > 0 else None
    except ValueError:
        print("Не понял число - таймер выключения НЕ включён.")
        return None


# ---------- основной цикл ----------
def main():
    global shutdown_hours

    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default=str(Path(__file__).with_name("targets")))
    ap.add_argument("--threshold", type=float, default=0.80)
    ap.add_argument("--scan", type=float, default=0.15, help="период сканирования, сек")
    ap.add_argument("--shutdown", type=float, metavar="ЧАСЫ",
                    help="выключить компьютер через N часов после первого F6")
    ap.add_argument("--test", metavar="IMG")
    args = ap.parse_args()

    if args.test:
        return run_test(args.test, args.folder, args.threshold)

    shutdown_hours = args.shutdown if args.shutdown is not None else ask_hours()
    if shutdown_hours:
        print(f"Таймер: компьютер выключится через {shutdown_hours} ч "
              f"после первого нажатия F6.")

    matcher = Matcher(args.folder)
    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    print("Окно игры должно быть видно целиком. F6 - старт/пауза, F7 - выход, "
          "F8 - отмена выключения.")

    last = {}
    fights = 0
    last_report = time.time()

    try:
        while not quit_flag:
            # таймер проверяем всегда, даже на паузе
            if deadline and time.time() >= deadline:
                do_shutdown()
                break

            if not running:
                time.sleep(0.1)
                continue

            if deadline and time.time() - last_report > 1800:
                left = int((deadline - time.time()) / 60)
                print(f"⏱ До выключения компьютера: {left} мин")
                last_report = time.time()

            screen, k = grab_screen()
            frame = matcher.prepare(screen)
            acted = False

            for name, cooldown, bright in TARGETS:
                if time.time() - last.get(name, 0) < cooldown:
                    continue
                r = matcher.find(frame, name, args.threshold, bright)
                if not r or not r["ready"]:
                    continue

                # короткая «реакция» и быстрая перепроверка перед кликом
                time.sleep(random.uniform(0.1, 0.35))
                screen2, k = grab_screen()
                r = matcher.find(matcher.prepare(screen2), name, args.threshold, bright)
                if not r or not r["ready"]:
                    break

                cx = (r["x"] + r["w"] / 2 + random.uniform(-r["w"] * 0.2, r["w"] * 0.2)) * k
                cy = (r["y"] + r["h"] / 2 + random.uniform(-r["h"] * 0.2, r["h"] * 0.2)) * k
                human_click(cx, cy)
                last[name] = time.time()
                if name == "1_fight.png":
                    fights += 1
                print(f"✔ {name}  (score {r['score']:.2f})  боёв: {fights}")
                acted = True
                break

            time.sleep(0.2 if acted else args.scan)

    except pyautogui.FailSafeException:
        print("Аварийная остановка (мышь в углу экрана).")
    except KeyboardInterrupt:
        pass
    finally:
        listener.stop()


if __name__ == "__main__":
    sys.exit(main())
