import os
import random
import argparse
from typing import List, Tuple

import numpy as np
import cv2

SEGMENT_MAP = {
    '0': [1, 1, 1, 1, 1, 1, 0],
    '1': [0, 1, 1, 0, 0, 0, 0],
    '2': [1, 1, 0, 1, 1, 0, 1],
    '3': [1, 1, 1, 1, 0, 0, 1],
    '4': [0, 1, 1, 0, 0, 1, 1],
    '5': [1, 0, 1, 1, 0, 1, 1],
    '6': [1, 0, 1, 1, 1, 1, 1],
    '7': [1, 1, 1, 0, 0, 0, 0],
    '8': [1, 1, 1, 1, 1, 1, 1],
    '9': [1, 1, 1, 1, 0, 1, 1],
}


def draw_segment_digit(img: np.ndarray, top_left: Tuple[int, int], size: Tuple[int, int], digit: str,
                       thickness: int, color: int) -> None:
    x, y = top_left
    w, h = size
    t = max(1, thickness)

    seg = []
    seg.append(((x + t, y), (x + w - t, y + t)))
    seg.append(((x + w - t, y + t), (x + w, y + h // 2 - t // 2)))
    seg.append(((x + w - t, y + h // 2 + t // 2), (x + w, y + h - t)))
    seg.append(((x + t, y + h - t), (x + w - t, y + h)))
    seg.append(((x, y + h // 2 + t // 2), (x + t, y + h - t)))
    seg.append(((x, y + t), (x + t, y + h // 2 - t // 2)))
    seg.append(((x + t, y + h // 2 - t // 2), (x + w - t, y + h // 2 + t // 2)))

    on = SEGMENT_MAP[digit]
    for flag, ((x1, y1), (x2, y2)) in zip(on, seg):
        if flag:
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), color, -1)


def draw_colon(img: np.ndarray, center: Tuple[int, int], dot_r: int, color: int) -> None:
    cx, cy = center
    cv2.circle(img, (cx, cy - 10), dot_r, color, -1)
    cv2.circle(img, (cx, cy + 10), dot_r, color, -1)


def render_time(h: int, m: int, height: int, width: int) -> np.ndarray:
    bg = np.zeros((height, width), dtype=np.uint8)
    color = random.randint(170, 255)
    thickness = random.randint(3, 6)

    margin_x = 8
    margin_y = 6
    digit_w = (width - 2 * margin_x - 3 * 10) // 4 
    digit_h = height - 2 * margin_y

    h1, h2 = f"{h:02d}"[0], f"{h:02d}"[1]
    m1, m2 = f"{m:02d}"[0], f"{m:02d}"[1]

    x = margin_x
    for d in [h1, h2]:
        draw_segment_digit(bg, (x, margin_y), (digit_w, digit_h), d, thickness, color)
        x += digit_w + 10
    draw_colon(bg, (x, height // 2), max(2, thickness // 2), color)
    x += 10
    for d in [m1, m2]:
        draw_segment_digit(bg, (x, margin_y), (digit_w, digit_h), d, thickness, color)
        x += digit_w + 10

    angle = np.random.uniform(-3, 3)
    M = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    bg = cv2.warpAffine(bg, M, (width, height), borderMode=cv2.BORDER_REFLECT)
    if random.random() < 0.6:
        bg = cv2.GaussianBlur(bg, (3, 3), 0)
    if random.random() < 0.6:
        noise = np.random.normal(0, 8, bg.shape).astype(np.int16)
        bg = np.clip(bg.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return bg


def main() -> None:
    parser = argparse.ArgumentParser(description='Generate synthetic HH:MM images (7-seg style)')
    parser.add_argument('--out', default='data_synth', help='Output folder')
    parser.add_argument('--height', type=int, default=64)
    parser.add_argument('--width', type=int, default=128)
    parser.add_argument('--all', action='store_true', help='Generate all 24*60 times')
    parser.add_argument('--n', type=int, default=2000, help='If not --all, number of random samples')
    parser.add_argument('--per_time', type=int, default=1, help='Images per unique time')
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)

    def save_time(h: int, m: int, idx: int = 0) -> None:
        img = render_time(h, m, args.height, args.width)
        name = f"{h:02d}_{m:02d}"
        if args.per_time > 1 or idx > 0:
            name += f"_{idx:02d}"
        cv2.imwrite(os.path.join(args.out, f"{name}.png"), img)

    if args.all:
        for h in range(24):
            for m in range(60):
                for k in range(args.per_time):
                    save_time(h, m, k)
    else:
        for _ in range(args.n):
            h = random.randint(0, 23)
            m = random.randint(0, 59)
            save_time(h, m)

    print('Synthetic generation done.')


if __name__ == '__main__':
    main()



