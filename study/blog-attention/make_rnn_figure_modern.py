"""블로그용 RNN 그림(모던 스타일)을 SVG로 만들고 크롬 헤드리스로 PNG를 뽑는다.

실행: python make_rnn_figure_modern.py
결과: 같은 폴더의 rnn-modern.svg, rnn-modern.png
"""
import subprocess
from pathlib import Path

HERE = Path(__file__).parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

SANS = "'Apple SD Gothic Neo', 'Pretendard', sans-serif"
MONO = "'SF Mono', Menlo, monospace"
INK, SUB, LINE, BLUE = "#191F28", "#6B7684", "#E5E8EB", "#3182F6"
COLOR = {"이": "#F59E0B", "영화": "#3182F6", "정말": "#10B981"}

# 예시 값. 처음엔 첫 단어를 그대로 담고, 그 뒤로 새 요약 = 0.5 x 이전 요약 + 0.5 x 새 단어
words = [("이", [1, 0]), ("영화", [0, 1]), ("정말", [1, 1])]


def fmt(v):
    return "[" + ", ".join(f"{x:g}" for x in v) + "]"


steps, summary, shares = [], None, {}
for w, v in words:
    if summary is None:
        summary, shares, calc = list(v), {w: 1.0}, ["처음엔 그대로 담기"]
    else:
        calc = [f"0.5 × {fmt(summary)}", f"+ 0.5 × {fmt(v)}"]
        summary = [0.5 * a + 0.5 * b for a, b in zip(summary, v)]
        shares = {k: s * 0.5 for k, s in shares.items()} | {w: 0.5}
    steps.append(dict(word=w, vec=v, calc=calc, out=list(summary), shares=dict(shares)))

# 본문 숫자와 맞는지 확인: "이"의 몫 1 -> 0.5 -> 0.25, 마지막 요약 [0.75, 0.75]
assert [s["shares"]["이"] for s in steps] == [1.0, 0.5, 0.25]
assert steps[-1]["out"] == [0.75, 0.75]

W_SVG, H_SVG = 1780, 860
CW, CH, CY = 360, 190, 320          # 카드 크기와 y
XS = [80, 620, 1160]                 # 카드 x
BAR_Y, BAR_H = 236, 40
CHIP_Y = 640

el = []
add = el.append


def text(x, y, s, size, color=INK, weight=400, anchor="middle", font=SANS):
    add(f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" font-weight="{weight}" '
        f'fill="{color}" text-anchor="{anchor}" dominant-baseline="central">{s}</text>')


def arrow(x1, y1, x2, y2, color=INK, w=2.5):
    add(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{w}" '
        f'marker-end="url(#ah)" stroke-linecap="round"/>')


# 제목: 계산 규칙
add(f'<rect x="{W_SVG/2-390}" y="40" width="780" height="64" rx="32" fill="#F2F4F6"/>')
text(W_SVG / 2, 72, "새 요약 = 0.5 × 이전 요약 + 0.5 × 새 단어", 30, weight=700)

# 막대 범례
text(80, 196, "요약 벡터 안의 몫", 22, SUB, 600, "start")
lx = 290
for name, c in COLOR.items():
    add(f'<circle cx="{lx}" cy="196" r="8" fill="{c}"/>')
    text(lx + 16, 196, name, 20, SUB, 500, "start")
    lx += 26 + 22 * len(name) + 24

for i, (x, s) in enumerate(zip(XS, steps)):
    cx = x + CW / 2
    # 몫 막대
    add(f'<clipPath id="bar{i}"><rect x="{x}" y="{BAR_Y}" width="{CW}" height="{BAR_H}" rx="10"/></clipPath>')
    bx = x
    for name in COLOR:
        share = s["shares"].get(name, 0)
        if not share:
            continue
        add(f'<rect x="{bx}" y="{BAR_Y}" width="{CW*share}" height="{BAR_H}" fill="{COLOR[name]}" '
            f'clip-path="url(#bar{i})"/>')
        text(bx + CW * share / 2, BAR_Y + BAR_H / 2 + 1, f"{share:g}", 19, "#FFFFFF", 700, font=MONO)
        bx += CW * share
    # 막대 사이 흰 구분선
    bx = x
    for name in list(COLOR)[:-1]:
        bx += CW * s["shares"].get(name, 0)
        if x < bx < x + CW:
            add(f'<line x1="{bx}" y1="{BAR_Y}" x2="{bx}" y2="{BAR_Y+BAR_H}" stroke="#fff" stroke-width="3"/>')

    # 계산 카드
    add(f'<rect x="{x}" y="{CY}" width="{CW}" height="{CH}" rx="20" fill="#FFFFFF" stroke="{LINE}" '
        f'stroke-width="2" filter="url(#sh)"/>')
    add(f'<circle cx="{x+38}" cy="{CY+38}" r="17" fill="{BLUE}"/>')
    text(x + 38, CY + 39, str(i + 1), 19, "#FFFFFF", 700)
    text(x + 66, CY + 38, f"{i+1}단계 · {s['word']} 읽기", 20, SUB, 600, "start")
    lines = s["calc"]
    y0 = CY + 92 if len(lines) == 2 else CY + 104
    for j, ln in enumerate(lines):
        text(cx, y0 + 34 * j, ln, 22 if len(lines) == 2 else 22, INK, 500,
             font=MONO if len(lines) == 2 else SANS)
    add(f'<line x1="{x+28}" y1="{CY+CH-48}" x2="{x+CW-28}" y2="{CY+CH-48}" stroke="{LINE}" stroke-width="1.5"/>')
    text(cx, CY + CH - 24, f"= {fmt(s['out'])}", 22, BLUE, 700, font=MONO)

    # 입력 단어 칩
    cw = 56 + 30 * len(s["word"])
    add(f'<rect x="{cx-cw/2}" y="{CHIP_Y}" width="{cw}" height="56" rx="28" fill="{COLOR[s["word"]]}"/>')
    text(cx, CHIP_Y + 29, s["word"], 26, "#FFFFFF", 700)
    text(cx, CHIP_Y + 92, fmt(s["vec"]), 22, SUB, 500, font=MONO)
    arrow(cx, CHIP_Y - 8, cx, CY + CH + 14, SUB, 2.5)

    # 다음 칸으로 넘어가는 요약 벡터
    x1, x2 = x + CW + 10, (XS[i + 1] - 14 if i < 2 else W_SVG - 24)
    arrow(x1, CY + CH / 2, x2, CY + CH / 2, INK, 3)
    label = fmt(s["out"])
    lw = 22 + 13.5 * len(label)
    mx = (x1 + x2) / 2
    add(f'<rect x="{mx-lw/2}" y="{CY+CH/2-58}" width="{lw}" height="38" rx="10" fill="#F2F4F6"/>')
    text(mx, CY + CH / 2 - 39, label, 20, INK, 600, font=MONO)
    if i == 2:
        text(mx, CY + CH / 2 + 32, "최종 요약", 19, SUB, 600)

text(W_SVG / 2, 820, "1단계가 끝나야 2단계, 2단계가 끝나야 3단계를 계산할 수 있다 · "
     "숫자는 예시 값이며, 실제 RNN은 0.5 대신 학습된 가중치를 쓴다", 19, "#8B95A1")

svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W_SVG}" height="{H_SVG}" viewBox="0 0 {W_SVG} {H_SVG}">
<defs>
<marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
<path d="M1 1L9 5L1 9z" fill="context-stroke"/></marker>
<filter id="sh" x="-10%" y="-10%" width="120%" height="130%"><feDropShadow dx="0" dy="6" stdDeviation="10" flood-color="#191F28" flood-opacity="0.06"/></filter>
</defs>
<rect width="100%" height="100%" fill="#FFFFFF"/>
{chr(10).join(el)}
</svg>'''

svg_path, png_path = HERE / "rnn-modern.svg", HERE / "rnn-modern.png"
svg_path.write_text(svg, encoding="utf-8")
html = HERE / ".rnn-modern.html"
html.write_text(f'<html><body style="margin:0">{svg}</body></html>', encoding="utf-8")
subprocess.run([CHROME, "--headless", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                f"--window-size={W_SVG},{H_SVG}", f"--screenshot={png_path}", html.as_uri()],
               check=True, capture_output=True)
html.unlink()
print(f"saved {png_path}")
