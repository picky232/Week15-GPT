"""Day 6 LayerNorm · FeedForward · TransformerBlock (교재 4.1~4.5) Manim 애니메이션. 자막만, 화면 아래.

렌더:  manim -qh day6_transformer_block.py Intro Norm FFN Shortcut Block
화면에서는 emb_dim 64 대신 8칸으로 보여 준다. FFN 가중치는 설명용 난수이고,
gradient 값은 교재 4.4 실험을 실제로 실행한 값이다.
"""
from manim import *
import numpy as np

FONT = "Apple SD Gothic Neo"
BG, BASE = "#121418", "#262A33"
POS, NEG = "#FFD666", "#58C4DD"
RED, GREEN = "#F0716A", "#8BD17C"
TEAL, ORANGE, PURPLE = "#5CD0B3", "#F2A65A", "#B4AEF0"
TOK = ["이", "영화", "정말", "재밌다"]
TOKC = ["#5B6B8C", "#6E66B8", "#2E8C78", "#B8603F"]
CHAPTERS = ["LayerNorm", "GELU와 FeedForward", "shortcut 연결", "TransformerBlock 조립"]
READ_BASE, READ_PER_CHAR = 1.6, 0.14


def kt(s, size=30, color=WHITE):
    return Text(s, font=FONT, font_size=size, color=color)


def num(v, fmt="{:g}"):
    return fmt.format(v).replace("-", "−")


def val_color(v):
    return interpolate_color(ManimColor(BASE), ManimColor(POS if v > 0 else NEG), min(1.0, abs(v) ** 0.75))


def bar(vals, s=0.45, stroke=GREY_B):
    return VGroup(*[Square(s, stroke_color=stroke, stroke_width=1.5, fill_color=val_color(v), fill_opacity=1)
                    for v in vals]).arrange(RIGHT, buff=0)


def box(label, color, w=1.0, h=0.7, fs=22):
    r = RoundedRectangle(width=w, height=h, corner_radius=0.1, stroke_color=color, stroke_width=3,
                         fill_color=color, fill_opacity=0.15)
    t = kt(label, fs, color)
    if t.width > w - 0.15:
        t.scale_to_fit_width(w - 0.15)
    return VGroup(r, t.move_to(r))


def vchart(vals, scale, base, x0, w=0.6, gap=0.2):
    """세로 막대: base 선에서 양수는 위, 음수는 아래로."""
    g = VGroup()
    for i, v in enumerate(vals):
        h = max(abs(v) * scale, 0.03)
        r = Rectangle(width=w, height=h, stroke_width=0, fill_color=POS if v >= 0 else NEG, fill_opacity=0.9)
        g.add(r.move_to([x0 + i * (w + gap), base + (h / 2 if v >= 0 else -h / 2), 0]))
    return g


def vlabels(chart, vals, size=22):
    return VGroup(*[kt(num(v), size, GREY_A).next_to(r, UP if v >= 0 else DOWN, 0.08) for r, v in zip(chart, vals)])


def panel(lines, x=1.2, y=2.3, size=24, gap=0.55, maxw=5.6):
    """오른쪽 계산판: (글, 색) 줄을 왼쪽 정렬로 쌓는다."""
    g = VGroup()
    for i, (s, c) in enumerate(lines):
        t = kt(s, size, c)
        if t.width > maxw:
            t.scale_to_fit_width(maxw)
        g.add(t.move_to([0, y - i * gap, 0]).align_to([x, 0, 0], LEFT))
    return g


def grid(vals, s=0.5):
    return VGroup(*[bar(r, s=s) for r in vals]).arrange(DOWN, buff=0.08)


# ---------------- 설명용 숫자 ----------------
X = np.array([2, 4, 4, 4, 5, 5, 7, 9], float)          # '재밌다' token 하나 (8칸)
MEAN, VAR = X.mean(), X.var()                          # var()는 n으로 나눈다 = unbiased=False
XC = X - MEAN
XN = XC / np.sqrt(VAR + 1e-5)
XH = XC / 2                                            # 화면 표시용 (eps 영향은 0.000002 수준)
assert MEAN == 5 and VAR == 4 and abs(X.var(ddof=1) - 32 / 7) < 1e-12
assert abs(XN.mean()) < 1e-9 and abs(XN.std() - 1) < 1e-5 and np.allclose(XN, XH, atol=1e-5)


def gelu(x):  # 과제 GELU와 같은 tanh 근사식
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3)))


assert round(gelu(-1.0), 3) == -0.159 and round(gelu(1.0), 3) == 0.841


def layer_norm(a):
    return (a - a.mean(-1, keepdims=True)) / np.sqrt(a.var(-1, keepdims=True) + 1e-5)


rng = np.random.default_rng(6)
LNT = rng.normal(0, 1, (4, 8))                         # 문장 표 (T=4, D=8)
LNT_B = LNT.copy()
LNT_B[1] *= 100                                        # '영화' 줄만 100배
assert np.allclose(layer_norm(LNT_B)[1], layer_norm(LNT)[1], atol=1e-3)

XT = rng.normal(0, 1, (4, 8))                          # FFN 입력 4줄
W1, W2 = rng.normal(0, 0.5, (8, 32)), rng.normal(0, 0.35, (32, 8))
H = XT @ W1
G = gelu(H)
Y = G @ W2
XT2 = XT.copy()
XT2[0] = rng.normal(0, 1, 8)                           # '이' 줄만 바꾼다
Y2 = gelu(XT2 @ W1) @ W2
assert (H[3] < 0).sum() >= 8 and np.allclose(Y2[1:], Y[1:]) and not np.allclose(Y2[0], Y[0])

# 교재 4.4 실험을 gpt-lab 환경(torch 2.x)에서 실행한 값:
#   layer_sizes [3,3,3,3,3,1], 입력 [1,0,-1], torch.manual_seed(123), MSELoss(target 0),
#   층별 weight.grad.abs().mean()
GRAD_NO = [0.0002, 0.0001, 0.0007, 0.0014, 0.005]
GRAD_SC = [0.2217, 0.2069, 0.329, 0.2666, 1.3259]


class Lesson(Scene):
    """자막은 아래 띠 · 단계마다 '자막 → 스포트라이트 → 움직임 하나 → 멈춤'."""
    chapter = 0
    nsteps = 0

    def setup(self):
        self.camera.background_color = BG
        self.band = Rectangle(width=14.3, height=1.0, stroke_width=0, fill_color="#08090C", fill_opacity=0.95) \
            .to_edge(DOWN, buff=0).set_z_index(20)
        self.dim = FullScreenRectangle(stroke_width=0, fill_color=BG, fill_opacity=0).set_z_index(5)
        self.add(self.band, self.dim)
        self._txt, self._ctr, self._need, self._t0, self._k = None, None, 0, 0, 0
        self.focused = []
        self.log = []
        if self.chapter:
            name = kt(f"{self.chapter}/{len(CHAPTERS)}  {CHAPTERS[self.chapter - 1]}", 22, GREY_B) \
                .to_corner(UL, buff=0.3)
            self.add(name.set_z_index(21))

    def _now(self):
        return self.renderer.time

    def _wait_read(self):
        rem = self._need - (self._now() - self._t0)
        if rem > 0.05:
            self.wait(rem)

    def focus(self, *mobs):
        for m in self.focused:
            m.set_z_index(0)
        for m in mobs:
            m.set_z_index(6)
        self.focused = list(mobs)
        return self.dim.animate.set_fill(opacity=0.8 if mobs else 0)

    def step(self, text, *anims, focus=None, rt=1.2, extra=0.6, then=()):
        self._wait_read()
        if self._txt is not None:
            self.play(FadeOut(self._txt), run_time=0.3)
        self._k += 1
        txt = kt(text, 30).move_to(self.band).set_z_index(21)
        if txt.width > 13.4:
            txt.scale_to_fit_width(13.4)
        swap = [FadeIn(txt, shift=UP * 0.1)]
        if self.nsteps:
            ctr = kt(f"단계 {self._k}/{self.nsteps}", 22, POS).to_corner(UR, buff=0.3).set_z_index(21)
            swap += [FadeIn(ctr)] + ([FadeOut(self._ctr)] if self._ctr else [])
            self._ctr = ctr
        if focus is not None:
            swap.append(self.focus(*focus))
        self.play(*swap, run_time=0.5)
        self._txt = txt
        if anims:
            self.play(*anims, run_time=rt)
        for more in then:
            self.play(*more, run_time=0.7)
        self._t0 = self._now()
        self._need = READ_BASE + READ_PER_CHAR * len(text) + extra
        self.log.append((round(self._t0, 2), text))

    def finish(self, fade=True):
        self._wait_read()
        assert not self.nsteps or self._k == self.nsteps, f"단계 수 {self._k} != {self.nsteps}"
        for t, s in self.log:
            print(f"CAPLOG\t{type(self).__name__}\t{t}\t{s}")
        if fade:
            self.play(FadeOut(Group(*[m for m in self.mobjects if m not in (self.band, self.dim)])), run_time=0.8)


# ---------------- 0. 질문 ----------------
class Intro(Lesson):
    def construct(self):
        title = kt("Day 6 · TransformerBlock", 52)
        sub = kt("교재 4.1~4.5 · 과제 LayerNorm, FeedForward, TransformerBlock", 26, GREY_B).next_to(title, DOWN, 0.4)
        self.play(FadeIn(title), FadeIn(sub))
        self.wait(2.5)
        self.play(FadeOut(title), FadeOut(sub))

        mixed = np.cumsum(XT, 0) / np.arange(1, 5)[:, None]     # 앞 token과 섞인 모습 (설명용)
        rin = grid(XT, s=0.3).move_to([-4.0, 0.4, 0])
        rout = grid(mixed, s=0.3).move_to([4.0, 0.4, 0])
        names = VGroup(*[kt(TOK[t], 22, TOKC[t]).next_to(rin[t], LEFT, 0.25) for t in range(4)])
        att = box("attention", ORANGE, w=2.4, h=2.0, fs=28).move_to([0, 0.4, 0])
        a1 = Arrow(rin.get_right(), att.get_left(), buff=0.2, color=GREY_B)
        a2 = Arrow(att.get_right(), rout.get_left(), buff=0.2, color=GREY_B)
        day5 = VGroup(rin, names, att, a1, a2, rout)
        self.step("Day 5까지: token 벡터 4줄 → attention → 서로 섞인 4줄",
                  FadeIn(rin), FadeIn(names), GrowArrow(a1), FadeIn(att), GrowArrow(a2),
                  TransformFromCopy(rin, rout), rt=1.8)

        items = [("token ID", GREY_B), ("embedding (Day 3)", GREY_B), ("TransformerBlock 1", POS),
                 ("TransformerBlock 2", POS), ("final_norm · out_head (Day 7)", GREY_B), ("다음 token 점수", GREY_B)]
        stack = VGroup(*[box(n, c, w=4.4, h=0.55, fs=22) for n, c in items]).arrange(DOWN, buff=0.3) \
            .move_to([-3.3, 0.35, 0])
        sarr = VGroup(*[Arrow(stack[i].get_bottom(), stack[i + 1].get_top(), buff=0.02, stroke_width=3,
                              max_tip_length_to_length_ratio=0.45, color=GREY_B) for i in range(5)])
        self.step("GPT 안에서 attention은 TransformerBlock 속 부품 하나다",
                  FadeOut(day5), LaggedStart(*[FadeIn(b, shift=DOWN * 0.15) for b in stack], lag_ratio=0.12),
                  FadeIn(sarr), rt=1.8)
        self.step("Smoke 설정: n_layers = 2 → 같은 모양 블록 2개, 벡터는 64칸",
                  Indicate(stack[2], color=POS), Indicate(stack[3], color=POS), focus=[stack[2], stack[3]])

        inner = [("LayerNorm", TEAL, "1장"), ("attention", ORANGE, "Day 5"), ("LayerNorm", TEAL, "1장"),
                 ("FeedForward", PURPLE, "2장"), ("shortcut (+)", GREEN, "3장")]
        parts = VGroup(*[VGroup(box(n, c, w=2.6, h=0.55, fs=22), kt(ch, 20, GREY_B))
                         for n, c, ch in inner])
        for p in parts:
            p[1].next_to(p[0], RIGHT, 0.25)
        parts.arrange(DOWN, buff=0.22, aligned_edge=LEFT).move_to([3.4, 0.35, 0])
        frame = SurroundingRectangle(parts, color=POS, buff=0.2, corner_radius=0.1)
        zoom = VGroup(DashedLine(stack[2].get_corner(UR), frame.get_corner(UL), color=POS),
                      DashedLine(stack[2].get_corner(DR), frame.get_corner(DL), color=POS))
        self.step("블록 하나를 열면: LayerNorm, attention, FeedForward, shortcut(+)",
                  Create(zoom), Create(frame), LaggedStart(*[FadeIn(p, shift=LEFT * 0.2) for p in parts],
                                                           lag_ratio=0.12),
                  focus=[stack[2], zoom, frame, parts], rt=1.8)
        self.step("오늘은 attention을 뺀 나머지를 만들고, 넷을 하나로 잇는다",
                  parts[1].animate.set_opacity(0.3),
                  *[Indicate(parts[i][0], color=WHITE, scale_factor=1.05) for i in (0, 2, 3, 4)],
                  focus=[stack[2], zoom, frame, parts])

        road = VGroup(*[kt(f"{i + 1}. {c}", 32) for i, c in enumerate(CHAPTERS)]) \
            .arrange(DOWN, aligned_edge=LEFT, buff=0.32).move_to([0, 0.3, 0])
        rtitle = kt("오늘 볼 순서", 30, POS).next_to(road, UP, 0.5)
        self.step("오늘 볼 순서", FadeOut(VGroup(stack, sarr, parts, frame, zoom)),
                  FadeIn(rtitle), LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in road], lag_ratio=0.15),
                  focus=[], rt=1.6)
        self.finish()


# ---------------- 1. LayerNorm ----------------
class Norm(Lesson):
    chapter, nsteps = 1, 18

    def construct(self):
        S, BY, X0 = 0.42, -1.7, -5.6
        ZY = BY + MEAN * S                                  # 평균 선 높이

        def ch(vals, base):
            return vchart(vals, S, base, X0)

        c0 = ch(X, BY)
        axis = Line([X0 - 0.5, BY, 0], [X0 + 7 * 0.8 + 0.5, BY, 0], color=GREY_B, stroke_width=2)
        l0 = vlabels(c0, X)
        who = kt("'재밌다' token 하나 = 8칸", 24, TOKC[3]).move_to([X0 + 2.8, 2.95, 0])
        self.step("token 하나 = 숫자 8칸짜리 벡터 (실제 Smoke 설정은 64칸)",
                  Create(axis), LaggedStart(*[GrowFromEdge(r, DOWN) for r in c0], lag_ratio=0.08),
                  FadeIn(l0), FadeIn(who), rt=1.6)
        self.step("층을 지날수록 값이 커지거나 쏠리면 학습이 불안정 → 크기를 맞춘다 (교재 4.2)",
                  Indicate(c0, color=WHITE, scale_factor=1.03))

        mline = DashedLine([X0 - 0.5, ZY, 0], [X0 + 7 * 0.8 + 0.5, ZY, 0], color=WHITE, dash_length=0.12)
        mlab = kt("평균 5", 22).next_to(mline, LEFT, 0.15)
        p1 = panel([("평균 = 8칸을 더해 8로 나눈 값", GREY_B),
                    ("(2+4+4+4+5+5+7+9) ÷ 8", WHITE),
                    ("= 40 ÷ 8 = 5", POS)])
        self.step("평균: 8칸을 더해 8로 나누면 5", Create(mline), FadeIn(mlab), FadeIn(p1),
                  focus=[c0, l0, mline, mlab, p1, axis])

        c1 = ch(XC, ZY)
        l1 = vlabels(c1, XC)
        p2 = panel([("x − 평균", GREY_B), ("= −3, −1, −1, −1, 0, 0, 2, 4", POS)], y=0.6)
        zero = kt("0", 22).next_to(mline, LEFT, 0.15)
        self.step("평균을 빼면: 평균 선이 새 0이 된다 (막대 끝은 그대로, 바닥만 이동)",
                  ReplacementTransform(c0, c1), ReplacementTransform(l0, l1), FadeOut(axis),
                  ReplacementTransform(mlab, zero), FadeIn(p2), focus=[c1, l1, mline, zero, p2, p1], rt=1.6)

        p3 = panel([("분산 = 0에서 떨어진 거리의 제곱을 평균", GREY_B),
                    ("(9+1+1+1+0+0+4+16) ÷ 8", WHITE),
                    ("= 32 ÷ 8 = 4", POS)])
        self.step("분산: 0에서 떨어진 거리를 제곱해 평균 내면 4", FadeOut(p1), FadeIn(p3),
                  focus=[c1, l1, mline, zero, p3, p2])
        p4 = panel([("표준편차 = √분산 = √4 = 2", POS)], y=-0.6)
        self.step("표준편차 = √분산 = 2 → 값들이 0에서 보통 2쯤 떨어져 있다", FadeIn(p4),
                  focus=[c1, l1, mline, zero, p3, p2, p4])

        c2 = ch(XH, ZY)
        l2 = vlabels(c2, XH)
        p5 = panel([("(x − 평균) ÷ 2", GREY_B), ("= −1.5, −0.5, −0.5, −0.5, 0, 0, 1, 2", POS)], y=-1.3)
        self.step("표준편차 2로 나누면 막대가 절반 높이로 줄어든다",
                  ReplacementTransform(c1, c2), ReplacementTransform(l1, l2), FadeIn(p5),
                  focus=[c2, l2, mline, zero, p3, p2, p4, p5], rt=1.6)
        self.step("결과: 평균 0, 표준편차 1 → 어떤 token이 들어와도 같은 범위가 된다",
                  Indicate(p5[1], color=POS), focus=[c2, l2, mline, zero, p5])

        formula = panel([("out = scale × (x − 평균)", WHITE), ("      ÷ √(분산 + eps) + shift", WHITE),
                         ("eps = 0.00001", GREY_B)], y=2.3)
        self.step("eps: 분산이 0이어도 0으로 나누지 않게 더하는 아주 작은 수",
                  FadeOut(VGroup(p2, p3, p4, p5)), FadeIn(formula), focus=[formula])
        p6 = panel([("분산은 칸 수 8로 나눈다: 32 ÷ 8 = 4", POS),
                    ("8 − 1 = 7로 나누면 32 ÷ 7 ≈ 4.57", GREY_B),
                    ("→ 편향 분산 (unbiased=False)", GREY_B)], y=0.4)
        self.step("분산은 8로 나눈다 (7이 아니라). 그래야 nn.LayerNorm과 값이 같다",
                  FadeIn(p6), focus=[formula, p6])

        p7 = panel([("scale: 8칸, 처음엔 모두 1", TEAL), ("shift: 8칸, 처음엔 모두 0", TEAL)], y=-1.0)
        self.step("scale·shift는 학습되는 값. 처음엔 1과 0이라 결과가 그대로다",
                  FadeOut(p6), FadeIn(p7), Indicate(formula[0], color=TEAL), focus=[formula, p7, c2, l2])
        c3 = ch(XH * 2 + 1, ZY)
        l3 = vlabels(c3, XH * 2 + 1)
        p8 = panel([("테스트: scale = 2, shift = 1", GREY_B), ("→ ×2 하고 +1 → 평균 1", POS)], y=-2.1)
        self.step("테스트는 scale = 2, shift = 1로 바꿔서 평균이 1이 되는지 본다",
                  ReplacementTransform(c2, c3), ReplacementTransform(l2, l3), FadeIn(p8),
                  focus=[c3, l3, mline, zero, p8, formula, p7], rt=1.6)

        # 표 (T, D)
        tb = grid(LNT, s=0.55).move_to([-0.6, 0.5, 0])
        names = VGroup(*[kt(TOK[t], 24, TOKC[t]).next_to(tb[t], LEFT, 0.3) for t in range(4)])
        dlab = kt("D = 8칸 (마지막 차원)", 22, GREY_B).next_to(tb, UP, 0.25)
        self.step("문장 하나 = token 4개 × 8칸 표 (T, D)",
                  FadeOut(VGroup(c3, l3, mline, zero, formula, p7, p8, who)),
                  FadeIn(tb), FadeIn(names), FadeIn(dlab), focus=[], rt=1.4)
        rrow = SurroundingRectangle(tb[3], color=GREEN, buff=0.06, stroke_width=4)
        rlab = kt("← 이 8칸으로 평균·분산", 22, GREEN).next_to(rrow, RIGHT, 0.2)
        self.step("평균·분산은 가로 한 줄 = token 하나의 8칸으로 구한다 (마지막 차원)",
                  Create(rrow), FadeIn(rlab), focus=[tb, names, rrow, rlab, dlab])
        rcol = SurroundingRectangle(VGroup(*[tb[t][2] for t in range(4)]), color=RED, buff=0.06, stroke_width=4)
        cx = Cross(rcol, stroke_color=RED, stroke_width=4, scale_factor=0.6)
        clab = kt("세로 ✗ : 다른 token끼리 섞임", 22, RED).next_to(tb, DOWN, 0.3)
        self.step("세로로 구하면 다른 token(또는 다른 문장)의 값이 섞인다 → 틀림",
                  Create(rcol), Create(cx), FadeIn(clab), focus=[tb, names, rrow, rlab, rcol, cx, clab])

        big = grid(LNT_B, s=0.55).move_to(tb)
        blab = kt("'영화' 줄만 ×100", 22, POS).next_to(rrow, RIGHT, 0.2).set_y(tb[1].get_y())
        after = grid(layer_norm(LNT_B), s=0.55).move_to(tb)
        alab = kt("줄마다 정규화 → 같은 범위", 22, GREEN).move_to(blab, aligned_edge=LEFT)
        self.step("'영화' 줄만 100배로 키운다: 값이 수십~수백으로 커진다",
                  FadeOut(VGroup(rcol, cx, clab, rrow, rlab)), Transform(tb, big), FadeIn(blab),
                  focus=[tb, names, blab, dlab], rt=1.2)
        self.step("줄마다 따로 맞추니 100배 큰 줄도 다른 줄과 같은 범위가 된다",
                  Transform(tb, after), ReplacementTransform(blab, alab),
                  focus=[tb, names, alab, dlab], rt=1.4)
        tag = kt("(B, T, 8)  →  LayerNorm  →  (B, T, 8)", 26, POS).move_to([0, -2.3, 0])
        self.step("모양은 그대로: (B, T, 8)이 들어가 (B, T, 8)이 나온다", FadeIn(tag, shift=UP * 0.1),
                  focus=[tb, names, alab, tag])
        self.finish()


# ---------------- 2. GELU와 FeedForward ----------------
class FFN(Lesson):
    chapter, nsteps = 2, 14

    def construct(self):
        ax = Axes(x_range=[-3, 3, 1], y_range=[-1, 3, 1], x_length=5.6, y_length=3.8, tips=False,
                  axis_config={"color": GREY_B}).move_to([-3.0, 0.4, 0])
        axl = VGroup(kt("입력", 20, GREY_B).next_to(ax.x_axis, RIGHT, 0.1),
                     kt("출력", 20, GREY_B).next_to(ax.y_axis, UP, 0.1))
        self.step("FeedForward 안에는 GELU라는 함수가 들어 있다. GELU부터 보자",
                  Create(ax), FadeIn(axl))
        relu = VGroup(Line(ax.c2p(-3, 0), ax.c2p(0, 0)), Line(ax.c2p(0, 0), ax.c2p(3, 3))) \
            .set_stroke(GREY_B, 5)
        rl = kt("ReLU", 24, GREY_B).move_to(ax.c2p(2.3, 3.0) + LEFT * 0.9)
        self.step("비교용 ReLU: 음수는 0으로, 양수는 그대로", Create(relu), FadeIn(rl))
        gc = ax.plot(gelu, x_range=[-3, 3], color=ORANGE, stroke_width=5)
        gl = kt("GELU", 24, ORANGE).move_to(ax.c2p(2.6, 1.6) + RIGHT * 0.3)
        self.step("GELU: 거의 같지만 꺾인 곳 없이 매끄럽게 휜다", Create(gc), FadeIn(gl), rt=1.6)

        d1 = VGroup(Dot(ax.c2p(-1, 0), color=GREY_B), Dot(ax.c2p(-1, gelu(-1)), color=ORANGE))
        p1 = panel([("입력 −1:  ReLU 0,  GELU −0.159", WHITE)], y=1.9)
        self.step("입력 −1 → ReLU는 0, GELU는 −0.159: 음수에도 작은 값이 남는다",
                  FadeIn(d1, scale=0.5), FadeIn(p1), focus=[ax, relu, gc, d1, p1, rl, gl])
        d2 = VGroup(Dot(ax.c2p(1, 1), color=GREY_B), Dot(ax.c2p(1, gelu(1)), color=ORANGE))
        p2 = panel([("입력 1:  ReLU 1,  GELU 0.841", WHITE)], y=1.3)
        self.step("입력 1 → ReLU는 1, GELU는 0.841", FadeIn(d2, scale=0.5), FadeIn(p2),
                  focus=[ax, relu, gc, d1, d2, p1, p2, rl, gl])
        p3 = panel([("선형 = 곧은 직선 하나 (y = a·x + b)", GREY_B),
                    ("ReLU·GELU = 0 근처에서 꺾이거나 휨", ORANGE),
                    ("→ 비선형", ORANGE)], y=0.2)
        self.step("선형 = 곧은 직선 하나. 꺾이거나 휜 함수는 비선형이다", FadeIn(p3),
                  focus=[ax, relu, gc, p3, rl, gl])

        # FFN 한 줄
        inp = bar(XT[3], s=0.45).move_to([0.8, 2.3, 0])
        hid = bar(H[3], s=0.2).move_to([0.8, 1.05, 0])
        hg = bar(G[3], s=0.2).move_to([0.8, -0.2, 0])
        out = bar(Y[3], s=0.45).move_to([0.8, -1.5, 0])
        left = VGroup(kt("입력 8칸", 22, TOKC[3]).next_to(inp, LEFT, 0.4),
                      kt("32칸 (4배)", 22, GREY_B).next_to(hid, LEFT, 0.4),
                      kt("GELU 후 32칸", 22, ORANGE).next_to(hg, LEFT, 0.4),
                      kt("출력 8칸", 22, PURPLE).next_to(out, LEFT, 0.4))
        steps_l = VGroup(kt("Linear 1", 20, GREY_B).move_to([5.6, 1.7, 0]),
                         kt("GELU", 20, ORANGE).move_to([5.6, 0.45, 0]),
                         kt("Linear 2", 20, GREY_B).move_to([5.6, -0.85, 0]))
        self.step("FeedForward: token 하나의 8칸 → Linear로 32칸(4배)",
                  FadeOut(VGroup(ax, axl, relu, rl, gc, gl, d1, d2, p1, p2, p3)),
                  FadeIn(inp), FadeIn(left[0]), focus=[], rt=1.0,
                  then=[[TransformFromCopy(inp, hid), FadeIn(left[1]), FadeIn(steps_l[0])]])
        self.step("GELU: 음수 칸은 0 가까이 줄고(어두워짐), 양수 칸은 거의 그대로",
                  TransformFromCopy(hid, hg), FadeIn(left[2]), FadeIn(steps_l[1]),
                  focus=[hid, hg, left[1], left[2], steps_l[1]])
        self.step("Linear로 다시 8칸 → 입력과 같은 크기로 돌아온다",
                  TransformFromCopy(hg, out), FadeIn(left[3]), FadeIn(steps_l[2]),
                  focus=[inp, hg, out, left[0], left[2], left[3], steps_l[2]])
        sz = panel([("실제 Smoke: 64 → 256 → 64", POS), ("테스트 설정: 32 → 128 → 32", GREY_B)],
                   x=-6.6, y=-2.3, gap=0.0)
        sz[1].next_to(sz[0], RIGHT, 0.8)
        self.step("실제 크기: Smoke는 64 → 256 → 64, 테스트 설정은 32 → 128 → 32",
                  FadeIn(sz), focus=[inp, hid, hg, out, left, steps_l, sz])
        p4 = panel([("GELU가 없으면 Linear 두 번 = 곱하기 두 번", GREY_B),
                    ("x → ×2 → ×3  =  x → ×6", POS),
                    ("→ Linear 하나와 같아진다", POS)], x=-6.4, y=1.2, maxw=6)
        self.step("GELU를 빼면 Linear 두 개가 Linear 하나와 같아진다 (테스트가 잡는다)",
                  FadeOut(VGroup(inp, hid, hg, out, left, steps_l, sz)), FadeIn(p4), focus=[], rt=1.0)

        # token별 독립
        rin = grid(XT, s=0.32).move_to([-4.2, 0.4, 0])
        rout = grid(Y, s=0.32).move_to([4.2, 0.4, 0])
        names = VGroup(*[kt(TOK[t], 22, TOKC[t]).next_to(rin[t], LEFT, 0.25) for t in range(4)])
        fbox = box("FeedForward", PURPLE, w=2.6, h=2.4, fs=26).move_to([0, 0.4, 0])
        arr = VGroup(*[VGroup(Arrow(rin[t].get_right(), [fbox.get_left()[0], rin[t].get_y(), 0], buff=0.15,
                                    stroke_width=3, color=GREY_B, max_tip_length_to_length_ratio=0.12),
                              Arrow([fbox.get_right()[0], rin[t].get_y(), 0], rout[t].get_left(), buff=0.15,
                                    stroke_width=3, color=GREY_B, max_tip_length_to_length_ratio=0.12))
                       for t in range(4)])
        self.step("FeedForward는 같은 계산을 token 줄마다 따로 한다",
                  FadeOut(p4), FadeIn(rin), FadeIn(names), FadeIn(fbox),
                  LaggedStart(*[AnimationGroup(GrowArrow(a[0]), GrowArrow(a[1])) for a in arr], lag_ratio=0.2),
                  TransformFromCopy(rin, rout), rt=1.8)
        new_in = bar(XT2[0], s=0.32).move_to(rin[0])
        new_out = bar(Y2[0], s=0.32).move_to(rout[0])
        same = VGroup(*[kt("그대로", 20, GREEN).next_to(rout[t], RIGHT, 0.2) for t in (1, 2, 3)])
        self.step("'이' 줄을 바꾸면 FeedForward 출력은 '이' 줄만 바뀐다",
                  Transform(rin[0], new_in), Transform(rout[0], new_out), FadeIn(same),
                  focus=[rin, rout, names, fbox, arr, same], rt=1.4)
        cmp = panel([("attention", ORANGE), ("token끼리 섞는다 → '이'를 바꾸면 뒤 줄도 바뀐다", WHITE),
                     ("FeedForward", PURPLE), ("token 하나 안의 8칸만 섞는다 → '이' 줄만 바뀐다", WHITE)],
                    x=-5.0, y=1.6, size=28, gap=0.75, maxw=10)
        self.step("token 사이를 섞는 건 attention, token 하나를 가공하는 건 FeedForward",
                  FadeOut(VGroup(rin, rout, names, fbox, arr, same)), FadeIn(cmp), focus=[], rt=1.0)
        self.finish()


# ---------------- 3. shortcut 연결 ----------------
class Shortcut(Lesson):
    chapter, nsteps = 3, 12

    def construct(self):
        xs = [-4.4 + 2.0 * i for i in range(5)]
        layers = VGroup(*[box(f"층 {i + 1}", GREY_B, w=1.3, h=0.9, fs=24).move_to([x, 0.9, 0])
                          for i, x in enumerate(xs)])
        sizes = VGroup(*[kt(s, 18, GREY_B).next_to(layers[i], UP, 0.1)
                         for i, s in enumerate(["3→3", "3→3", "3→3", "3→3", "3→1"])])
        xin = kt("[1, 0, −1]", 22).move_to([-6.3, 0.9, 0])
        loss = kt("loss", 24, RED).move_to([5.9, 0.9, 0])
        pts = [xin.get_right(), *[p for l in layers for p in (l.get_left(), l.get_right())], loss.get_left()]
        flow = VGroup(*[Arrow(pts[2 * i], pts[2 * i + 1], buff=0.1, stroke_width=3, color=GREY_B,
                              max_tip_length_to_length_ratio=0.3) for i in range(6)])
        self.step("교재 4.4 실험: 층 5개짜리 작은 신경망, 입력 [1, 0, −1]",
                  FadeIn(xin), LaggedStart(*[FadeIn(l) for l in layers], lag_ratio=0.1), FadeIn(sizes),
                  FadeIn(loss), LaggedStart(*[GrowArrow(a) for a in flow], lag_ratio=0.1), rt=1.8)
        back = Arrow([5.6, 2.4, 0], [-5.6, 2.4, 0], color=RED, stroke_width=4, buff=0)
        bl = kt("역전파: loss에서 거꾸로", 22, RED).next_to(back, UP, 0.1)
        self.step("학습 = loss에서 거꾸로 가며 층마다 gradient를 구해 가중치를 고친다",
                  GrowArrow(back), FadeIn(bl), rt=1.6)
        gdef = kt("gradient = 가중치를 살짝 바꿀 때 loss가 변하는 정도", 24, GREY_A).move_to([0, -0.6, 0])
        self.step("gradient가 0에 가까우면 그 층의 가중치는 거의 고쳐지지 않는다", FadeIn(gdef))

        BY, GS = -2.35, 1.25

        def gbars(vals, color):
            return VGroup(*[Rectangle(width=0.8, height=max(v * GS, 0.02), stroke_width=0, fill_color=color,
                                      fill_opacity=0.9).move_to([xs[i], BY + max(v * GS, 0.02) / 2, 0])
                            for i, v in enumerate(vals)])

        b0 = gbars(GRAD_NO, GREY_B)
        n0 = VGroup(*[kt(num(v), 22, WHITE).move_to([xs[i], BY + 0.3, 0]) for i, v in enumerate(GRAD_NO)])
        gt = kt("층별 gradient 크기 (실제로 실행한 값)", 22, GREY_B).move_to([0, -0.6, 0])
        base = Line([xs[0] - 0.8, BY, 0], [xs[-1] + 0.8, BY, 0], color=GREY_B, stroke_width=2)
        self.step("층별 gradient 크기: 막대가 안 보일 만큼 작다",
                  ReplacementTransform(gdef, gt), Create(base), FadeIn(b0), FadeIn(n0), rt=1.4)
        self.step("앞쪽 층일수록 0에 가깝다 → 앞 층은 거의 학습되지 않는다 (gradient 소실)",
                  Indicate(n0[0], color=RED), Indicate(n0[1], color=RED),
                  focus=[layers[0], layers[1], n0[0], n0[1], base, gt])

        skips = VGroup()
        for i in range(4):
            a = CurvedArrow(layers[i].get_left() + LEFT * 0.3 + UP * 0.45,
                            layers[i].get_right() + RIGHT * 0.3 + UP * 0.45, angle=-TAU / 3, color=GREEN,
                            stroke_width=4)
            skips.add(a)
        sl = kt("출력 = x + 층(x)", 24, GREEN).move_to([-0.4, 3.0, 0])
        self.step("shortcut: 층의 결과에 들어온 x를 그대로 더한다 → 출력 = x + 층(x)",
                  FadeOut(VGroup(back, bl)), LaggedStart(*[Create(s) for s in skips], lag_ratio=0.15),
                  FadeIn(sl), focus=[], rt=1.6)
        self.step("층 5는 3칸 → 1칸이라 x와 칸 수가 달라 더할 수 없다 → shortcut 없음",
                  Indicate(layers[4], color=RED), Indicate(sizes[4], color=RED),
                  focus=[layers[4], sizes[4]])

        b1 = gbars(GRAD_SC, GREEN)
        n1 = VGroup(*[kt(num(v), 22, GREEN).next_to(b1[i], UP, 0.08) for i, v in enumerate(GRAD_SC)])
        self.step("같은 초기값으로 shortcut만 넣고 다시 재면",
                  ReplacementTransform(b0, b1), ReplacementTransform(n0, n1), focus=[], rt=1.6)
        self.step("첫 층 gradient: 0.0002 → 0.2217, 약 1000배 커졌다",
                  Indicate(n1[0], color=GREEN), focus=[layers[0], b1[0], n1[0], base, gt])
        why = panel([("x + 층(x)를 x로 미분 = 1 + 층의 미분", WHITE),
                     ("→ 더하기 길로 gradient가 줄지 않고 전해진다", GREEN)], x=-5.2, y=-0.6, maxw=10)
        self.step("이유: 더하기 길(x)로는 gradient가 줄지 않고 앞 층까지 전해진다",
                  FadeOut(gt), FadeIn(why), focus=[why, skips])

        # 칸 수가 같아야 더할 수 있다
        xv, fv = [1, 2, 0, -1], [0.5, -1, 2, 0]
        sv = [a + b for a, b in zip(xv, fv)]

        def numrow(vals, color, y):
            sq = [Square(0.7, stroke_color=color, stroke_width=2) for _ in vals]
            cells = VGroup(*[VGroup(s, kt(num(v), 22).move_to(s)) for s, v in zip(sq, vals)]).arrange(RIGHT, buff=0)
            return cells.move_to([0.6, y, 0])

        rx, rf, rs = numrow(xv, WHITE, 1.6), numrow(fv, PURPLE, 0.6), numrow(sv, GREEN, -0.7)
        labs = VGroup(kt("x", 24).next_to(rx, LEFT, 0.4), kt("+ 층(x)", 24, PURPLE).next_to(rf, LEFT, 0.4),
                      kt("=", 24, GREEN).next_to(rs, LEFT, 0.4))
        line = Line(rf.get_corner(DL) + DOWN * 0.2 + LEFT * 0.2, rf.get_corner(DR) + DOWN * 0.2 + RIGHT * 0.2,
                    color=GREY_B)
        self.step("더하기는 같은 자리 칸끼리: [1, 2, 0, −1] + [0.5, −1, 2, 0]",
                  FadeOut(VGroup(xin, layers, sizes, loss, flow, base, b1, n1, skips, sl, why)),
                  FadeIn(rx), FadeIn(rf), FadeIn(labs[:2]), focus=[], rt=1.0,
                  then=[[Create(line), TransformFromCopy(VGroup(rx, rf), rs), FadeIn(labs[2])]])
        a8 = bar(np.zeros(8), s=0.3).move_to([-3.2, -2.1, 0])
        a32 = bar(np.zeros(32), s=0.18).move_to([2.6, -2.1, 0])
        bad = VGroup(kt("8칸", 20).next_to(a8, UP, 0.08), kt("+", 28, RED).move_to([-1.3, -2.1, 0]),
                     kt("32칸", 20).next_to(a32, UP, 0.08))
        self.step("8칸 + 32칸은 짝이 안 맞아 못 더한다 → 그래서 FeedForward도 8칸으로 돌아온다",
                  FadeIn(a8), FadeIn(a32), FadeIn(bad[0]), FadeIn(bad[2]), FadeIn(bad[1], scale=1.6))
        self.finish()


# ---------------- 4. TransformerBlock 조립 ----------------
class Block(Lesson):
    chapter, nsteps = 4, 15

    def construct(self):
        spec = [("x", WHITE), ("norm1", TEAL), ("att", ORANGE), ("drop", GREY_B), ("+", GREEN),
                ("norm2", TEAL), ("ff", PURPLE), ("drop", GREY_B), ("+", GREEN), ("출력", WHITE)]
        nodes = VGroup()
        for name, c in spec:
            if name == "+":
                nodes.add(VGroup(Circle(0.28, color=c, stroke_width=3), kt("+", 30, c)))
            else:
                nodes.add(box(name, c, w=0.9 if name in ("x", "출력") else 1.0, h=0.7))
        nodes.arrange(RIGHT, buff=0.32).move_to([0, -0.3, 0])
        arrows = VGroup(*[Arrow(nodes[i].get_right(), nodes[i + 1].get_left(), buff=0.04, stroke_width=3,
                                color=GREY_B, max_tip_length_to_length_ratio=0.35) for i in range(9)])
        arc1 = CurvedArrow(arrows[0].get_center() + UP * 0.05, nodes[4].get_top() + UP * 0.03, angle=-TAU / 4,
                           color=GREEN, stroke_width=4)
        arc2 = CurvedArrow(arrows[4].get_center() + UP * 0.05, nodes[8].get_top() + UP * 0.03, angle=-TAU / 4,
                           color=GREEN, stroke_width=4)
        notes = {1: "1장", 2: "Day 5", 4: "3장", 5: "1장", 6: "2장", 8: "3장"}
        subs = VGroup(*[kt(s, 18, GREY_B).next_to(nodes[i], DOWN, 0.15) for i, s in notes.items()])
        sub_of = dict(zip(notes, subs))
        tin = kt("(B, T, 8)", 22, POS).next_to(nodes[0], DOWN, 0.5)
        tout = kt("(B, T, 8)", 22, POS).next_to(nodes[9], DOWN, 0.5)

        self.step("입력 x: (B, T, 8). 문장 B개, 문장마다 token T개, token마다 8칸",
                  FadeIn(nodes[0]), FadeIn(tin))
        al = kt("shortcut", 22, GREEN).next_to(arc1, UP, 0.08)
        self.step("x를 shortcut으로 따로 들고 간다 (정규화하기 전의 x)",
                  GrowArrow(arrows[0]), Create(arc1), FadeIn(al), rt=1.4)
        self.step("norm1: token마다 평균 0, 표준편차 1로 맞춘다 (1장)",
                  FadeIn(nodes[1]), FadeIn(sub_of[1]), GrowArrow(arrows[1]))
        self.step("att: token끼리 정보를 섞는다 (Day 5, 미래는 mask)",
                  FadeIn(nodes[2]), FadeIn(sub_of[2]), GrowArrow(arrows[2]))
        self.step("drop: 학습 때만 일부 칸을 0으로 지운다. 평가(eval) 때는 그대로 통과",
                  FadeIn(nodes[3]), GrowArrow(arrows[3]))
        self.step("+ : 들고 온 x를 더한다 → 첫 번째 경로 끝",
                  FadeIn(nodes[4]), FadeIn(sub_of[4]), Indicate(arc1, color=GREEN))
        al2 = kt("shortcut", 22, GREEN).next_to(arc2, UP, 0.08)
        path2 = [nodes[5], nodes[6], nodes[7], nodes[8], nodes[9]]
        self.step("두 번째 경로도 같은 모양: 들고 가서 norm2 → ff → drop → 더하기",
                  GrowArrow(arrows[4]), Create(arc2), FadeIn(al2),
                  LaggedStart(*[FadeIn(n) for n in path2], lag_ratio=0.15),
                  LaggedStart(*[GrowArrow(a) for a in arrows[5:]], lag_ratio=0.15),
                  FadeIn(sub_of[5]), FadeIn(sub_of[6]), FadeIn(sub_of[8]), rt=2.0)
        pre = VGroup(SurroundingRectangle(nodes[1], color=TEAL, buff=0.08),
                     SurroundingRectangle(nodes[5], color=TEAL, buff=0.08))
        pl = kt("pre-LN: 각 경로 맨 앞에서 정규화", 22, TEAL).move_to([0, -2.1, 0])
        self.step("정규화를 각 경로의 '앞'에 둔다 = pre-LN",
                  Create(pre), FadeIn(pl), focus=[nodes[1], nodes[5], pre, pl])

        main1 = VMobject().set_points_as_corners([n.get_center() for n in nodes[:5]])
        main2 = VMobject().set_points_as_corners([arrows[4].get_center(), *[n.get_center() for n in nodes[5:]]])
        d1, s1 = Dot(color=ORANGE, radius=0.11), Dot(color=GREEN, radius=0.11)
        d2, s2 = Dot(color=PURPLE, radius=0.11), Dot(color=GREEN, radius=0.11)
        self.step("따라가기 1: x가 att에서 섞이는 동안 원래 x는 위로 건너가 + 에서 만난다",
                  FadeOut(VGroup(pre, pl)), MoveAlongPath(d1, main1), MoveAlongPath(s1, arc1),
                  focus=[], rt=2.4, then=[[FadeOut(d1), FadeOut(s1), Flash(nodes[4], color=GREEN)]])
        self.step("따라가기 2: 그 결과가 ff에서 가공되는 동안 다시 건너가 + 에서 만난다",
                  MoveAlongPath(d2, main2), MoveAlongPath(s2, arc2), rt=2.4,
                  then=[[FadeOut(d2), FadeOut(s2), Flash(nodes[8], color=GREEN)]])
        self.step("출력도 (B, T, 8): 입력과 모양이 같아서 블록을 이어 붙일 수 있다",
                  FadeIn(tout, scale=1.3), Indicate(tin, color=POS),
                  focus=[nodes[0], nodes[9], tin, tout])

        whole = VGroup(nodes, arrows, arc1, arc2, al, al2, subs, tin, tout)
        blocks = VGroup(*[box(f"TransformerBlock {i}", POS, w=4.6, h=0.75, fs=26) for i in (1, 2)])
        ins = kt("(B, T, 8)", 22, GREY_B)
        mid = kt("(B, T, 8)", 22, GREY_B)
        outs = kt("(B, T, 8)", 22, GREY_B)
        col = VGroup(ins, blocks[0], mid, blocks[1], outs).arrange(DOWN, buff=0.35).move_to([0, 0.4, 0])
        nl = kt("Smoke: n_layers = 2", 24, POS).next_to(col, RIGHT, 0.8)
        nxt = kt("Day 7: 이 앞뒤에 embedding과 out_head를 붙여 GPTModel 완성", 22, GREY_B) \
            .next_to(col, DOWN, 0.35)
        self.step("Smoke 설정은 블록 2개를 차례로 통과한다 (n_layers = 2)",
                  ReplacementTransform(whole, blocks[0]), focus=[], rt=1.2,
                  then=[[FadeIn(ins), FadeIn(mid), FadeIn(blocks[1], shift=DOWN * 0.2), FadeIn(outs), FadeIn(nl)],
                        [FadeIn(nxt)]])

        tests = panel([("테스트가 확인하는 것", POS),
                       ("· 출력 모양 = 입력 모양, 그런데 값은 입력과 달라야 함", WHITE),
                       ("· attention과 FeedForward 양쪽에 gradient가 닿음", WHITE),
                       ("· 두 경로의 출력을 0으로 만들면 블록 출력 = 입력 (shortcut)", WHITE),
                       ("· 미래 token을 바꿔도 과거 출력은 그대로 (causal)", WHITE),
                       ("· eval 모드에서 두 번 호출하면 결과가 같음 (dropout 꺼짐)", WHITE)],
                      x=-6.0, y=2.4, size=26, gap=0.7, maxw=12)
        self.step("테스트 5가지: shortcut을 빼면 모양은 맞아도 shortcut 테스트에서 걸린다",
                  FadeOut(VGroup(col, nl, nxt)), LaggedStart(*[FadeIn(t, shift=RIGHT * 0.2) for t in tests],
                                                            lag_ratio=0.12), rt=2.0, extra=4.0)

        summary = panel([("정리", POS),
                         ("LayerNorm: token 한 줄의 8칸을 평균 0, 표준편차 1로", TEAL),
                         ("FeedForward: token마다 따로 8 → 32 → GELU → 8", PURPLE),
                         ("shortcut: 출력 = x + 경로(x) → gradient가 앞 층까지 전해짐", GREEN),
                         ("TransformerBlock: (norm → att → +) 다음 (norm → ff → +), 모양 유지", WHITE)],
                        x=-6.0, y=2.4, size=26, gap=0.75, maxw=12.4)
        self.step("정리: 부품 셋과 그 연결 방식", FadeOut(tests),
                  LaggedStart(*[FadeIn(t, shift=RIGHT * 0.2) for t in summary], lag_ratio=0.15), rt=2.0,
                  extra=5.0)
        qs = panel([("selfcheck Day 6 질문 (직접 답해 보기)", POS),
                    ("1. LayerNorm은 어떤 값들을 묶어 평균과 분산을 계산하며, 그 이유는?", WHITE),
                    ("2. attention과 FeedForward 중 token 사이 정보를 섞는 모듈은?", WHITE),
                    ("3. shortcut 연결에서 입력과 변환 결과가 같은 크기여야 하는 이유는?", WHITE)],
                   x=-6.0, y=2.0, size=26, gap=0.85, maxw=12.4)
        self.step("selfcheck 질문 3개에 영상 없이 답해 보자", FadeOut(summary),
                  LaggedStart(*[FadeIn(t, shift=RIGHT * 0.2) for t in qs], lag_ratio=0.15), rt=2.0, extra=6.0)
        self.finish()
