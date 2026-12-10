"""README 어텐션 섹션용 그림 3장을 SVG로 만들고 크롬 헤드리스로 PNG를 뽑는다.

실행: python study/readme-figures/make_attention_figures.py
결과: images/attention-1-rnn-vs-attention.png, attention-2-steps.png, attention-3-tradeoff.png, transformer-block.png, freeze-1-fail.png, freeze-2-success.png
"""
import math
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "images"
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

SANS = "'Apple SD Gothic Neo', 'Pretendard', sans-serif"
MONO = "'SF Mono', Menlo, monospace"
INK, SUB, LINE, BG = "#1F2937", "#64748B", "#CBD5E1", "#F8FAFC"
PURPLE, PURPLE_BG = "#7C3AED", "#F5F3FF"
GRAY, GRAY_BG = "#94A3B8", "#F1F5F9"
TEAL, TEAL_BG = "#0D9488", "#F0FDFA"
RED = "#E11D48"


class Fig:
    def __init__(self, w, h):
        self.w, self.h, self.el = w, h, []

    def add(self, s):
        self.el.append(s)

    def text(self, x, y, s, size=20, color=INK, weight=400, anchor="middle", font=SANS):
        if color == SUB:
            return
        self.add(f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" font-weight="{weight}" '
                 f'fill="{color}" text-anchor="{anchor}" dominant-baseline="central">{s}</text>')

    def rect(self, x, y, w, h, fill="#FFFFFF", stroke=LINE, sw=2, rx=12, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
                 f'stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def line(self, x1, y1, x2, y2, color=INK, w=2.5, arrow=True, opacity=1):
        m = ' marker-end="url(#ah)"' if arrow else ""
        self.add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}" '
                 f'stroke-linecap="round" opacity="{opacity}"{m}/>')

    def path(self, d, color=INK, w=2.5, arrow=True):
        m = ' marker-end="url(#ah)"' if arrow else ""
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{w}" stroke-linecap="round"{m}/>')

    def chip(self, cx, cy, s, color, w=96, h=44, size=20):
        self.rect(cx - w / 2, cy - h / 2, w, h, color, color, 0, rx=h / 2)
        self.text(cx, cy + 1, s, size, "#FFFFFF", 700)

    def save(self, name):
        svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}">
<defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
<path d="M1 1L9 5L1 9z" fill="context-stroke"/></marker></defs>
<rect width="100%" height="100%" fill="#FFFFFF"/>
{chr(10).join(self.el)}
</svg>'''
        png = OUT / f"{name}.png"
        html = OUT / f".{name}.html"
        html.write_text(f'<html><body style="margin:0">{svg}</body></html>', encoding="utf-8")
        subprocess.run([CHROME, "--headless", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                        f"--window-size={self.w},{self.h}", f"--screenshot={png}", html.as_uri()],
                       check=True, capture_output=True)
        html.unlink()
        print(f"saved {png}")


TOKENS = ["이", "영화", "정말", "너무", "재밌"]


# ---------- 그림 1: RNN vs 어텐션 ----------
def fig1():
    f = Fig(1640, 760)
    f.text(820, 50, "RNN은 한 칸씩 전달하고, 어텐션은 직접 본다", 34, INK, 800)
    f.text(820, 95, "다섯 번째 토큰 '재밌'이 첫 번째 토큰 '이'의 정보를 얻는 길", 21, SUB)

    for px, title, color, bg in [(40, "RNN", GRAY, GRAY_BG), (840, "어텐션", PURPLE, PURPLE_BG)]:
        f.rect(px, 135, 760, 590, bg, bg, 0, rx=24)
        f.text(px + 40, 175, title, 26, color, 800, anchor="start")

    xs = [100 + i * 140 for i in range(5)]
    chip_y, box_y = 560, 330

    # RNN: h1 -> h2 -> ... -> h5, 각 토큰이 아래에서 들어간다
    for i, x in enumerate(xs):
        cx = x + 40
        red = i == 0
        f.chip(cx, chip_y, TOKENS[i], RED if red else GRAY)
        f.line(cx, chip_y - 24, cx, box_y + 34, RED if red else GRAY, 2.5)
        f.rect(cx - 40, box_y - 32, 80, 64, "#FFFFFF", RED if i >= 0 and i <= 4 and False else LINE, 2)
        f.text(cx, box_y, f"h{i + 1}", 22, INK, 700, font=MONO)
        f.text(cx, box_y - 58, f"{i + 1}번째", 16, SUB)
        if i < 4:
            f.line(cx + 42, box_y, cx + 96, box_y, RED, 3.5)
    f.text(420, 222, "'이'의 정보가 4번의 변환을 거쳐 도착", 24, RED, 600)
    f.text(420, 640, "① 거리가 멀수록 정보가 흐려진다", 21, INK, 600)
    f.text(420, 680, "② h2는 h1이 끝나야 계산 → 순서대로만 가능", 21, INK, 600)

    # 어텐션: 모든 위치 출력이 동시에, '재밌' 출력은 모든 토큰에 직접 연결
    ox = 800
    for i, x in enumerate(xs):
        cx = ox + x + 40
        last = i == 4
        f.chip(cx, chip_y, TOKENS[i], PURPLE if i in (0, 4) else "#A78BFA")
        f.rect(cx - 40, box_y - 32, 80, 64, "#FFFFFF", PURPLE if last else LINE, 3 if last else 2)
        f.text(cx, box_y, f"o{i + 1}", 22, INK, 700, font=MONO)
        f.text(cx, box_y - 58, "동시에", 16, SUB)
    tx = ox + xs[4] + 40
    for i, x in enumerate(xs):
        cx = ox + x + 40
        f.line(cx, chip_y - 24, tx - (4 - i) * 6, box_y + 34, RED if i == 0 else PURPLE, 3.5 if i == 0 else 2.5,
               opacity=1 if i == 0 else 0.55)
    f.text(1220, 222, "'이' → '재밌' 한 번에 연결", 24, RED, 600)
    f.text(1220, 640, "① 거리와 상관없이 한 번에 닿는다", 21, INK, 600)
    f.text(1220, 680, "② 모든 위치를 행렬곱 한 번에 계산", 21, INK, 600)
    f.save("attention-1-rnn-vs-attention")


# ---------- 그림 2: 어텐션 계산 4단계 ----------
def fig2():
    toks = ["영화", "정말", "재밌"]
    scores = [1, 2, 3]
    e = [math.exp(s) for s in scores]
    w = [v / sum(e) for v in e]
    assert [round(v, 2) for v in w] == [0.09, 0.24, 0.67]

    f = Fig(1680, 640)
    f.text(840, 50, "'재밌'이 문맥을 읽는 4단계", 34, INK, 800)
    f.text(840, 95, "Q = 내가 찾는 정보 · K = 내가 가진 정보의 표지 · V = 실제로 건네줄 내용", 21, SUB)

    pw, ph, py, gap = 375, 430, 150, 40
    px = [40 + i * (pw + gap) for i in range(4)]
    titles = ["① 점수 = Q·K ÷ √D", "② 미래 칸 가리기", "③ softmax로 비율", "④ 비율대로 V 섞기"]
    for i, x in enumerate(px):
        f.rect(x, py, pw, ph, PURPLE_BG if i in (0, 3) else BG, PURPLE if i in (0, 3) else LINE, 2, rx=20)
        f.text(x + pw / 2, py + 40, titles[i], 23, PURPLE if i in (0, 3) else INK, 800)
        if i < 3:
            f.line(x + pw + 6, py + ph / 2, x + pw + gap - 6, py + ph / 2, INK, 3)

    # ① 점수
    x = px[0]
    for j, (t, s) in enumerate(zip(toks, scores)):
        y = py + 130 + j * 85
        f.text(x + 30, y, "Q(재밌) · K(", 19, INK, 500, anchor="start", font=MONO)
        f.chip(x + 218, y, t, "#A78BFA", 72, 36, 17)
        f.text(x + 258, y, ")", 19, INK, 500, anchor="start", font=MONO)
        f.text(x + 300, y, f"= {s}", 22, PURPLE, 800, anchor="start", font=MONO)
    f.text(x + pw / 2, py + ph - 40, "관련 있을수록 점수가 크다", 18, SUB)

    # ② causal mask 3x3
    x = px[1]
    c, gx, gy = 70, x + 110, py + 110
    for j, t in enumerate(toks):
        f.text(gx + c * j + c / 2, gy - 22, t, 19, INK, 700)
        f.text(gx - 14, gy + c * j + c / 2, t, 19, INK, 700, anchor="end")
    for r in range(3):
        for col in range(3):
            fut = col > r
            hl = r == 2
            f.rect(gx + c * col + 3, gy + c * r + 3, c - 6, c - 6,
                   "#E2E8F0" if fut else ("#DDD6FE" if hl else "#FFFFFF"), PURPLE if hl else LINE, 2, rx=8)
            f.text(gx + c * col + c / 2, gy + c * r + c / 2, "−∞" if fut else ("✓" if hl else ""), 22,
                   INK if fut else PURPLE, 700)
    f.text(x + pw / 2, py + ph - 60, "앞 단어는 뒤 단어를 못 본다", 18, SUB)
    f.text(x + pw / 2, py + ph - 32, "'재밌'은 셋 다 본다", 21, PURPLE, 600)

    # ③ softmax 막대
    x = px[2]
    bw = 200
    for j, (t, v) in enumerate(zip(toks, w)):
        y = py + 120 + j * 80
        f.text(x + 30, y + 18, t, 19, INK, 600, anchor="start")
        f.rect(x + 95, y, bw, 36, "#FFFFFF", LINE, 2, rx=8)
        f.rect(x + 95, y, max(bw * v, 12), 36, PURPLE, PURPLE, 0, rx=8)
        f.text(x + 95 + bw + 12, y + 18, f"{v:.2f}", 20, INK, 700, anchor="start", font=MONO)
    f.text(x + pw / 2, py + ph - 60, "점수 [1, 2, 3] → 비율, 합은 1", 18, SUB)
    f.text(x + pw / 2, py + ph - 32, "점수 1 차이가 비율 약 2.7배", 18, SUB)

    # ④ 가중합
    x = px[3]
    for j, (t, v) in enumerate(zip(toks, w)):
        y = py + 120 + j * 66
        if j:
            f.text(x + 40, y, "+", 20, INK, 700, anchor="start", font=MONO)
        f.text(x + 70, y, f"{v:.2f} ×", 20, INK, 700, anchor="start", font=MONO)
        f.text(x + 160, y, f"V({t})", 20, INK, 600, anchor="start", font=MONO)
    f.line(x + 40, py + 300, x + pw - 40, py + 300, LINE, 2, arrow=False)
    f.text(x + pw / 2, py + 335, "= 문맥이 섞인 새 '재밌'", 21, PURPLE, 800)
    f.text(x + pw / 2, py + ph - 32, "head마다 따로 계산 (Basic: 6개)", 18, SUB)
    f.save("attention-2-steps")


# ---------- 그림 3: 기억 방식과 비용, 하이브리드 ----------
def fig3():
    f = Fig(1680, 900)
    f.text(840, 50, "과거를 어떻게 기억하느냐의 선택", 34, INK, 800)
    f.text(840, 95, "토큰 6개를 읽은 뒤 각 구조가 들고 있는 것", 21, SUB)

    cols = [
        ("RNN", GRAY, GRAY_BG, "고정 크기 상태 하나", "n에 비례", "먼 정보가 흐려짐\n병렬 학습 불가"),
        ("어텐션", PURPLE, PURPLE_BG, "과거 토큰의 K, V 전부", "n² · KV cache 계속 증가", "길어질수록 비싸다"),
        ("SSM (Mamba)", TEAL, TEAL_BG, "고정 크기 상태 + 선택", "n에 비례", "앞 내용을 그대로\n복사·검색하는 일에 약함"),
    ]
    cw, gap, top = 507, 40, 135
    for i, (name, color, bg, mem, cost, weak) in enumerate(cols):
        x = 40 + i * (cw + gap)
        cx = x + cw / 2
        f.rect(x, top, cw, 545, bg, bg, 0, rx=24)
        f.text(cx, top + 42, name, 26, color, 800)

        # 토큰 6개
        ty = top + 105
        for k in range(6):
            tx = x + 60 + k * 80
            f.rect(tx - 26, ty - 18, 52, 36, color, color, 0, rx=18)
            f.text(tx, ty + 1, f"t{k + 1}", 16, "#FFFFFF", 700, font=MONO)

        my = top + 175
        if i == 1:
            # 토큰마다 K, V 블록이 쌓인다
            for k in range(6):
                tx = x + 60 + k * 80
                f.line(tx, ty + 20, tx, my - 4, color, 2, opacity=0.6)
                f.rect(tx - 26, my, 52, 32, "#FFFFFF", color, 2, rx=6)
                f.text(tx, my + 16, "K", 15, color, 700, font=MONO)
                f.rect(tx - 26, my + 38, 52, 32, "#FFFFFF", color, 2, rx=6)
                f.text(tx, my + 54, "V", 15, color, 700, font=MONO)
            f.text(cx, my + 100, "토큰이 늘수록 계속 쌓인다", 17, SUB)
        else:
            # 모든 토큰이 고정 크기 상자 하나로 모인다
            bx, bw = cx - 80, 160
            for k in range(6):
                tx = x + 60 + k * 80
                f.line(tx, ty + 20, cx + (k - 2.5) * 22, my - 2, color, 2, opacity=0.6)
            f.rect(bx, my, bw, 70, "#FFFFFF", color, 3, rx=10)
            f.text(cx, my + 35, "h", 26, color, 800, font=MONO)
            f.text(cx, my + 100, "몇 개를 읽어도 크기 그대로" if i == 0 else "기억할 것만 골라 담는다", 17, SUB)

        # 기억 방식 / 비용 / 약점
        rows = [("기억", mem), ("비용", cost), ("약점", weak)]
        for r, (k, v) in enumerate(rows):
            ry = top + 340 + r * 70
            f.text(x + 40, ry, k, 18, SUB, 700, anchor="start")
            for li, part in enumerate(v.split("\n")):
                f.text(x + 110, ry + li * 26 - (13 if "\n" in v else 0), part, 19,
                       RED if k == "약점" else INK, 600, anchor="start")

    # 하이브리드 띠: Qwen3-Next 48층 = (선형 3 + 어텐션 1) x 12
    hy = 730
    f.text(40, hy, "그래서 섞는다 · Qwen3-Next 48층", 22, INK, 800, anchor="start")
    sw, sg = 28, 4
    total = 48 * sw + 47 * sg
    sx = (1680 - total) / 2
    for k in range(48):
        attn = k % 4 == 3
        f.rect(sx + k * (sw + sg), hy + 30, sw, 50, PURPLE if attn else TEAL, PURPLE if attn else TEAL, 0, rx=5)
    f.rect(sx, hy + 110, 22, 22, TEAL, TEAL, 0, rx=4)
    f.text(sx + 32, hy + 121, "Gated DeltaNet (선형, 고정 크기 상태) 36층", 18, INK, 500, anchor="start")
    f.rect(sx + 520, hy + 110, 22, 22, PURPLE, PURPLE, 0, rx=4)
    f.text(sx + 552, hy + 121, "어텐션 12층 · 4층마다 1층", 18, INK, 500, anchor="start")
    f.save("attention-3-tradeoff")


# ---------- 그림 4: TransformerBlock 한 층 ----------
def fig4():
    f = Fig(1680, 460)
    f.text(840, 50, "TransformerBlock 한 층", 34, INK, 800)
    f.text(840, 95, "정규화 → 계산 → 입력에 더하기, 이것을 두 번 · 들어올 때와 나갈 때 모양이 (B, T, C)로 같아 N층을 그대로 쌓는다", 20, SUB)

    cy = 320
    # 두 구역 배경
    for x0, x1, title, color, bg in [(165, 880, "① 토큰끼리 정보 교환", PURPLE, PURPLE_BG),
                                     (915, 1555, "② 토큰마다 따로 가공", TEAL, TEAL_BG)]:
        f.rect(x0, 215, x1 - x0, 215, bg, bg, 0, rx=20)
        f.text(x0 + 24, 243, title, 19, color, 800, anchor="start")

    def box(cx, w, label, sub=None, stroke=LINE, fill="#FFFFFF", color=INK, sw=2):
        f.rect(cx - w / 2, cy - 34, w, 68, fill, stroke, sw, rx=12)
        f.text(cx, cy, label, 20, color, 700, font=MONO)
        if sub:
            f.text(cx, cy + 66, sub, 16, SUB, 500)

    def plus(cx):
        f.add(f'<circle cx="{cx}" cy="{cy}" r="24" fill="#FFFFFF" stroke="{INK}" stroke-width="2.5"/>')
        f.text(cx, cy + 1, "+", 26, INK, 800)

    f.rect(30, cy - 34, 110, 68, "#FFFFFF", LINE, 2, rx=12)
    f.text(85, cy, "x", 24, INK, 800, font=MONO)
    f.text(85, cy + 16, "(B, T, C)", 14, SUB, 500, font=MONO)

    box(255, 130, "norm1", "LayerNorm")
    box(455, 200, "Attention", "다른 위치를 본다", PURPLE, PURPLE_BG, PURPLE, 3)
    box(645, 120, "dropout")
    plus(800)
    box(1000, 130, "norm2", "LayerNorm")
    box(1195, 200, "FeedForward", "C → 4C → GELU → C", TEAL, TEAL_BG, TEAL, 3)
    box(1385, 120, "dropout")
    plus(1500)

    f.rect(1570, cy - 34, 100, 68, "#FFFFFF", LINE, 2, rx=12)
    f.text(1620, cy, "출력", 22, INK, 800)
    f.text(1620, cy + 16, "(B, T, C)", 14, SUB, 500, font=MONO)

    # 본선 화살표
    for a, b in [(140, 190), (320, 355), (555, 585), (705, 776), (824, 935), (1065, 1095), (1295, 1325),
                 (1445, 1476), (1524, 1570)]:
        f.line(a, cy, b - 2, cy, INK, 2.5)
    # shortcut: 입력을 그대로 더한다
    for xs, xp in [(160, 800), (880, 1500)]:
        f.path(f"M{xs} {cy} V160 H{xp} V{cy - 26}", RED, 2.5)
    f.text(480, 142, "shortcut", 21, RED, 600)
    f.text(1190, 142, "shortcut", 21, RED, 600)
    f.text(850, cy - 26, "x'", 18, INK, 700, font=MONO)
    f.save("transformer-block")


# ---------- 그림 5, 6: freeze 안 됐을 때 / 됐을 때 (숫자는 Smoke 모델로 직접 찍은 값) ----------
GREEN = "#16A34A"


def freeze_code(f, x, y, w, lines, size=22):
    h = 36 + 34 * len(lines)
    f.rect(x, y, w, h, INK, INK, 0, rx=12)
    for k, ln in enumerate(lines):
        f.add(f'<text x="{x + 24}" y="{y + 35 + 34 * k}" font-family="{MONO}" font-size="{size}" '
              f'font-weight="600" fill="#FFFFFF" xml:space="preserve" dominant-baseline="central">{ln}</text>')
    return y + h


def freeze_pill(f, cx, cy, s, color, w=220):
    f.rect(cx - w / 2, cy - 28, w, 56, color, color, 0, rx=28)
    f.text(cx, cy + 1, s, 26, "#FFFFFF", 800)


def freeze_tree(f, x0, y0, on, tag=None):
    """GPTModel -> 모듈 3개 -> 텐서 2개씩. on이면 스위치가 켜진(보라) 상태."""
    w = 600
    cx = x0 + w / 2
    f.rect(cx - 110, y0, 220, 64, "#FFFFFF", INK, 2.5, rx=12)
    f.text(cx, y0 + 33, "GPTModel", 24, INK, 800, font=MONO)
    if tag:
        f.rect(cx + 125, y0 + 6, 165, 52, "#FFF1F2", RED, 2.5, rx=10, dash="6 5")
        f.text(cx + 207, y0 + 33, "효과 없음", 21, RED, 800)
    mods = ["tok_emb", "trf_blocks", "out_head"]
    for k, m in enumerate(mods):
        mx = x0 + 100 + k * 200
        f.line(cx, y0 + 66, mx, y0 + 118, GRAY, 2.5, arrow=False)
        f.rect(mx - 80, y0 + 120, 160, 52, "#FFFFFF", LINE, 2, rx=10)
        f.text(mx, y0 + 147, m, 20, INK, 700, font=MONO)
        for t in range(2):
            tx = mx - 40 + t * 80
            f.line(mx, y0 + 174, tx, y0 + 214, GRAY, 2, arrow=False)
            color = PURPLE if on else GRAY
            f.rect(tx - 32, y0 + 216, 64, 64, "#FFFFFF", color, 2.5, rx=10)
            # 토글 스위치: 켜짐은 보라, 꺼짐은 회색
            f.rect(tx - 22, y0 + 237, 44, 22, color if on else "#E2E8F0", color, 0, rx=11)
            f.add(f'<circle cx="{tx + (11 if on else -11)}" cy="{y0 + 248}" r="9" fill="#FFFFFF"/>')
    f.text(cx, y0 + 315, "텐서마다 붙은 requires_grad 스위치 (실제로는 31개)", 19, SUB, 600)


def fig5():
    f = Fig(1500, 820)
    f.text(750, 55, "안 됐을 때 · 모델에 스위치를 달았다", 36, RED, 800)
    f.text(750, 102, "Smoke 모델(텐서 31개)에 직접 써 보고 찍어서 확인했다", 22, SUB)

    x = 50
    f.text(x, 175, "① 쓴 코드", 24, INK, 800, anchor="start")
    y = freeze_code(f, x, 200, 580, ["model.requires_grad = False"], 24)
    f.text(x, y + 40, "→ 오류 없이 실행됨. 얼었다고 생각했다", 21, INK, 600, anchor="start")

    f.text(x, 380, "② 찍어 보기 (학습 가능한 텐서 수)", 24, INK, 800, anchor="start")
    y = freeze_code(f, x, 405, 580, ["sum(p.requires_grad", "    for p in model.parameters())"], 22)
    freeze_pill(f, x + 130, y + 60, "31 / 31", RED)
    f.text(x + 270, y + 60, "하나도 안 얼었다", 26, RED, 800, anchor="start")

    f.rect(690, 150, 760, 480, "#FFF1F2", "#FFF1F2", 0, rx=24)
    f.text(720, 185, "왜? 스위치는 그대로 켜져 있었다", 24, RED, 800, anchor="start")
    freeze_tree(f, 720, 225, on=True, tag=True)

    f.rect(50, 690, 1400, 90, "#FFFFFF", RED, 2.5, rx=20)
    f.text(750, 735, "requires_grad는 모델이 아니라 모델 안의 텐서마다 있는 스위치였다", 26, INK, 800)
    f.save("freeze-1-fail")


def fig6():
    f = Fig(1500, 860)
    f.text(750, 55, "됐을 때 · 텐서마다 스위치를 끈다", 36, GREEN, 800)
    f.text(750, 102, "두 방법 모두 찍어 보니 학습 가능한 텐서가 0개", 22, SUB)

    x = 50
    f.text(x, 175, "방법 1 · 텐서마다 하나씩", 24, INK, 800, anchor="start")
    y = freeze_code(f, x, 200, 580, ["for p in model.parameters():", "    p.requires_grad = False"], 22)
    freeze_pill(f, x + 130, y + 50, "0 / 31", GREEN)

    f.text(x, 420, "방법 2 · 한 번에 (끝에 _)", 24, INK, 800, anchor="start")
    y = freeze_code(f, x, 445, 580, ["model.requires_grad_(False)"], 24)
    freeze_pill(f, x + 130, y + 50, "0 / 31", GREEN)
    f.text(x + 270, y + 50, "안의 텐서 전부에 적용", 21, SUB, 600, anchor="start")

    f.rect(690, 150, 760, 480, "#F0FDF4", "#F0FDF4", 0, rx=24)
    f.text(720, 185, "텐서 스위치가 전부 꺼졌다", 24, GREEN, 800, anchor="start")
    freeze_tree(f, 720, 225, on=False)

    f.rect(50, 680, 1400, 140, "#FFFFFF", GREEN, 2.5, rx=20)
    f.text(750, 722, "최종 prepare_for_classification", 24, INK, 800)
    f.text(750, 760, "전부 끈 뒤 마지막 블록 · final_norm · 새 out_head만 다시 켠다", 22, INK, 600)
    f.text(750, 796, "학습 가능 텐서 17 / 32 · 숫자 50,050 / 121,090개", 22, GREEN, 800)
    f.save("freeze-2-success")

if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
