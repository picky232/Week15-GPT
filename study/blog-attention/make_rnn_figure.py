"""블로그용 손그림 RNN 그림을 만든다.

실행: python make_rnn_figure.py <손글씨 폰트 .ttf 경로> [출력 PNG 경로]
폰트를 주지 않으면 맥 기본 한글 폰트(애플 SD 산돌고딕)를 쓴다.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

FONT = sys.argv[1] if len(sys.argv) > 1 else "/System/Library/Fonts/AppleSDGothicNeo.ttc"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).with_name("rnn-handdrawn.png")

INK = "#2b2b2b"
WORD_COLOR = {"이": "#f08a3c", "영화": "#4a90c2", "정말": "#6bb36b"}

# 예시 값. 규칙: 처음엔 첫 단어를 그대로 담고, 그 뒤로 새 요약 = 0.5 x 이전 요약 + 0.5 x 새 단어
words = [("이", [1, 0]), ("영화", [0, 1]), ("정말", [1, 1])]
summary, shares, steps = None, {}, []
for w, v in words:
    if summary is None:
        summary, shares = list(v), {w: 1.0}
        calc = "처음엔 그대로 담기"
    else:
        prev = summary
        summary = [0.5 * a + 0.5 * b for a, b in zip(prev, v)]
        shares = {k: s * 0.5 for k, s in shares.items()}
        shares[w] = 0.5
        calc = (prev, v)
    steps.append((w, v, calc, list(summary), dict(shares)))


def fmt(vec):
    return "[" + ", ".join(f"{x:g}" for x in vec) + "]"


# 본문 숫자와 맞는지 확인: "이"의 몫 1 -> 0.5 -> 0.25, 마지막 요약 [0.75, 0.75]
assert [s[4]["이"] for s in steps] == [1.0, 0.5, 0.25]
assert steps[-1][3] == [0.75, 0.75]

font_manager.fontManager.addfont(FONT)
font_name = font_manager.FontProperties(fname=FONT).get_name()

with plt.xkcd(scale=1.2, length=120, randomness=2):
    plt.rcParams["font.family"] = font_name
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["hatch.color"] = "#d8ccb0"
    fig, ax = plt.subplots(figsize=(14.5, 7.2), dpi=180)
    ax.set_xlim(0, 14.5)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    ax.text(7.25, 6.75, "새 요약 = 0.5 × 이전 요약 + 0.5 × 새 단어",
            ha="center", va="center", fontsize=30, color=INK)

    centers = [1.9, 6.6, 11.3]
    W, H, Y0 = 2.9, 1.5, 2.9
    for i, (cx, (w, v, calc, summ, sh)) in enumerate(zip(centers, steps)):
        x0 = cx - W / 2
        # 계산 칸: 손그림 테두리 + 빗금 채우기
        ax.add_patch(FancyBboxPatch((x0, Y0), W, H, boxstyle="round,pad=0.05,rounding_size=0.15",
                                    fc="#fdf6e3", ec=INK, lw=2.2, hatch="//", alpha=0.9))
        ax.add_patch(FancyBboxPatch((x0, Y0), W, H, boxstyle="round,pad=0.05,rounding_size=0.15",
                                    fc="none", ec=INK, lw=2.2))
        ax.text(x0 + 0.05, Y0 + H + 0.05, str(i + 1), ha="center", va="center", fontsize=24, color=INK,
                bbox=dict(boxstyle="circle,pad=0.25", fc="white", ec=INK, lw=2))
        if isinstance(calc, str):
            lines = [calc]
        else:
            prev, vec = calc
            lines = [f"0.5×{fmt(prev)}", f"+ 0.5×{fmt(vec)}"]
        for j, line in enumerate(lines):
            ax.text(cx + 0.15, Y0 + H / 2 + (0.25 if len(lines) == 2 else 0) - 0.5 * j, line,
                    ha="center", va="center", fontsize=22, color=INK,
                    bbox=dict(fc="#fdf6e3", ec="none", pad=1))

        # 아래: 들어오는 단어
        ax.text(cx, 1.15, w, ha="center", va="center", fontsize=34, color=WORD_COLOR[w])
        ax.text(cx, 0.6, fmt(v), ha="center", va="center", fontsize=22, color=INK)
        ax.annotate("", xy=(cx, Y0 - 0.1), xytext=(cx, 1.55),
                    arrowprops=dict(arrowstyle="-|>", color=INK, lw=2))

        # 위: 요약 안에서 단어별 몫 (막대)
        bx, by, bh = x0, 5.0, 0.45
        for k, name in enumerate(n for n in ["이", "영화", "정말"] if sh.get(n, 0)):
            s = sh[name]
            ax.add_patch(plt.Rectangle((bx, by), W * s, bh, fc=WORD_COLOR[name], ec=INK, lw=1.6,
                                       hatch="xx" if name == "이" else None, alpha=0.85))
            ax.text(bx + W * s / 2, by + bh + 0.28 if (W * s < 1.2 and k % 2 == 0) else by - 0.28,
                    f"{name} {s:g}", ha="center", va="center",
                    fontsize=18, color=INK)
            bx += W * s

    ax.text(0.45, 6.05, "요약 벡터 안의 몫", ha="left", va="center", fontsize=22, color=INK)

    # 칸 사이로 넘어가는 요약 벡터
    for i in range(3):
        x_from = centers[i] + W / 2 + 0.08
        x_to = centers[i + 1] - W / 2 - 0.08 if i < 2 else 14.4
        ax.annotate("", xy=(x_to, Y0 + H / 2), xytext=(x_from, Y0 + H / 2),
                    arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=2.6))
        label_x = (x_from + x_to) / 2 if i < 2 else 13.55
        ax.text(label_x, Y0 + H / 2 + 0.35, fmt(steps[i][3]), ha="center", va="bottom",
                fontsize=19, color="#c0392b")
    ax.text(13.55, Y0 + H / 2 - 0.35, "최종 요약", ha="center", va="top", fontsize=19, color="#c0392b")

    ax.text(7.25, -0.25, "1이 끝나야 2, 2가 끝나야 3을 계산한다. 숫자는 예시 값이고, 실제 RNN은 0.5 대신 학습된 가중치를 쓴다.",
            ha="center", va="bottom", fontsize=18, color="#666666")

    fig.savefig(OUT, bbox_inches="tight", facecolor="white")
    print(f"saved {OUT}")
