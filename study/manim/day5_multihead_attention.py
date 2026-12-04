"""Day 5 Causal Multi-Head Attention (교재 3.5.2~3.6) Manim 애니메이션.

렌더:  manim -qh day5_multihead_attention.py Day4Recap WhyHeads SplitHeads HeadsIn3D OneCall MergeHeads CausalCheck
예시 문장 "이 영화 정말 재밌다", d_out 8, head 2개 x 4칸, context_length 6.
숫자는 모두 예시 값이고 아래 numpy 계산에서 나온다 (WhyHeads의 비율만 손으로 정한 값).
"""
from manim import *
import numpy as np

FONT = "Apple SD Gothic Neo"
BG = "#121418"
POS = "#FFD666"
NEG = "#58C4DD"
BASE = "#262A33"
TEAL = "#5CD0B3"
PURPLE = "#B4AEF0"
RED = "#F0716A"
GOLD = "#C9A227"
GREEN = "#8BD17C"
MASKED = "#3A1E22"
TOK = ["이", "영화", "정말", "재밌다"]
TOKC = ["#5B6B8C", "#6E66B8", "#2E8C78", "#B8603F"]
HEADC = [POS, TEAL]
READ_BASE, READ_PER_CHAR = 1.4, 0.13  # 자막 하나가 화면에 머무는 최소 시간

# ---------------- 예시 숫자 ----------------
T, DOUT, H, D, CTX = 4, 8, 2, 4, 6
rng = np.random.default_rng(11)
X = rng.normal(size=(T, DOUT))
Wq, Wk, Wv, Wo = (rng.normal(scale=0.6, size=(DOUT, DOUT)) for _ in range(4))
FUTURE = np.triu(np.ones((T, T)), 1).astype(bool)


def heads(M):
    return [M[:, h * D:(h + 1) * D] for h in range(H)]


def attn(Qh, Kh, Vh):
    S = Qh @ Kh.T / np.sqrt(D)
    S2 = np.where(FUTURE, -np.inf, S)
    W = np.exp(S2 - S2.max(1, keepdims=True))
    W /= W.sum(1, keepdims=True)
    return S, W, W @ Vh


def mha(Xin):
    outs = [attn(q, k, v) for q, k, v in zip(heads(Xin @ Wq), heads(Xin @ Wk), heads(Xin @ Wv))]
    ctx = np.concatenate([o[2] for o in outs], axis=1)
    return outs, ctx, ctx @ Wo


OUTS, CTXV, OUT1 = mha(X)
X2 = X.copy()
X2[3] = rng.normal(size=DOUT)  # 마지막 token만 바꿈
OUTS2, _, OUT2 = mha(X2)

for _, W_, _ in OUTS:
    assert np.allclose(W_.sum(1), 1), "attention 줄 합이 1이 아님"
    assert np.all(W_[FUTURE] == 0), "미래 칸이 0이 아님"
assert np.allclose(OUT1[:3], OUT2[:3]), "미래를 바꿨는데 과거 출력이 바뀜"
assert not np.allclose(OUT1[3], OUT2[3]), "마지막 줄도 그대로임"

# Day4Recap: head 1에서 query "정말"(2), key "영화"(1) 한 칸을 손으로 계산
Q1, K1, V1 = (heads(M)[0] for M in (X @ Wq, X @ Wk, X @ Wv))
QR, KR = Q1.round(2), K1.round(2)
TERMS = QR[2] * KR[1]
assert abs(TERMS.sum() / 2 - OUTS[0][0][2, 1]) < 0.02, "반올림 값으로 한 손 계산이 실제 점수와 다름"
ROW = OUTS[0][0][2]            # 정말 줄 점수 (재밌다 칸은 미래)
EXPS = np.exp(ROW[:3])
WROW = OUTS[0][1][2]
assert np.allclose(EXPS / EXPS.sum(), WROW[:3]) and WROW[3] == 0
assert np.allclose(WROW[:3] @ V1[:3], OUTS[0][2][2])

# WhyHeads: query "재밌다"의 손으로 정한 예시 비율
SCENE1_W = [[0.05, 0.10, 0.75, 0.10], [0.10, 0.60, 0.10, 0.20]]
assert all(abs(sum(w) - 1) < 1e-9 for w in SCENE1_W)

# SplitHeads: 칸 이름 "이0" = 이 token의 0번 칸
LAB = [[f"{TOK[t][0]}{d}" for d in range(DOUT)] for t in range(T)]
FLAT = [c for row in LAB for c in row]  # 메모리 순서
GOOD = [[row[h * D:(h + 1) * D] for row in LAB] for h in range(H)]
BAD = [[FLAT[h * 16 + r * 4: h * 16 + r * 4 + 4] for r in range(T)] for h in range(H)]
assert [r[0][0] for r in GOOD[0]] == ["이", "영", "정", "재"]
assert [r[0][0] for r in BAD[0]] == ["이", "이", "영", "영"]
assert [r[0][0] for r in BAD[1]] == ["정", "정", "재", "재"]

# OneCall: dropout(p=0.5) 예시 — 지울 칸을 고정해 둔다 (head 1, 미래가 아닌 칸만)
DROP = {(1, 0), (2, 1), (3, 0), (3, 2)}
assert all(not FUTURE[r, c] for r, c in DROP)

# MergeHeads: transpose 후 읽는 순서 (블록 번호 = head * 4 + token)
READ = [h * T + t for t in range(T) for h in range(H)]
assert READ == [0, 4, 1, 5, 2, 6, 3, 7]


# ---------------- 도우미 ----------------
def kt(s, size=30, color=WHITE):
    return Text(s, font=FONT, font_size=size, color=color)


def val_color(v):
    return interpolate_color(ManimColor(BASE), ManimColor(POS if v > 0 else NEG), min(1.0, abs(v) ** 0.75))


def w_color(w):
    return interpolate_color(ManimColor(BASE), ManimColor(GOLD), min(1.0, w))


def tok_fill(t):
    return interpolate_color(ManimColor(BASE), ManimColor(TOKC[t]), 0.85)


def grid(rows, cols, size, label=None, fill=None, fs=18, stroke=GREY_B):
    g = VGroup()
    for r in range(rows):
        row = VGroup()
        for c in range(cols):
            sq = Square(size, stroke_color=stroke, stroke_width=1.5,
                        fill_color=fill(r, c) if fill else BASE, fill_opacity=1)
            cell = VGroup(sq)
            if label:
                cell.add(kt(label(r, c), fs).move_to(sq))
            row.add(cell)
        g.add(row.arrange(RIGHT, buff=0))
    return g.arrange(DOWN, buff=0)


def tok_of(lab):
    return "이영정재".index(lab[0])


class Paced:
    """자막 하나가 글자 수에 맞는 시간만큼 머문 뒤에 다음 자막으로 넘어가게 한다."""

    def setup(self):
        self.camera.background_color = BG
        self._cap = None
        self._need = 0
        self._since = 0

    def _fix(self, m):
        if isinstance(self, ThreeDScene):
            self.add_fixed_in_frame_mobjects(m)
            self.remove(m)
        return m

    def hold(self, extra=0.0):
        rem = self._need - (self.renderer.time - self._since)
        self.wait(max(extra, rem, 0.1))

    def cap(self, text, size=30):
        if self._cap is not None:
            rem = self._need - (self.renderer.time - self._since)
            if rem > 0.05:
                self.wait(rem)
        new = kt(text, size).to_edge(UP, buff=0.4)
        if new.width > 13.2:
            new.scale_to_fit_width(13.2)
        self._fix(new)
        anims = [FadeIn(new, shift=DOWN * 0.1)]
        if self._cap is not None:
            anims.append(FadeOut(self._cap, shift=UP * 0.1))
        self._cap = new
        self._need = READ_BASE + READ_PER_CHAR * len(text)
        self._since = self.renderer.time
        return anims

    def quiz(self, question, secs=6):
        self.hold()
        q = kt(question, 30)
        if q.width > 10.4:
            q.scale_to_fit_width(10.4)
        title = kt("멈추고 예측해 보기", 30, POS)
        body = VGroup(title, q).arrange(DOWN, buff=0.45)
        box = RoundedRectangle(width=11.4, height=body.height + 1.0, corner_radius=0.2,
                               fill_color="#1C2030", fill_opacity=1, stroke_color=POS, stroke_width=2)
        card = self._fix(VGroup(box, body).move_to(ORIGIN))
        self.play(FadeIn(card, scale=0.95))
        self.wait(secs)
        self.play(FadeOut(card))

    def clear_all(self):
        self.hold()
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.8)
        self._cap = None


class Base(Paced, Scene):
    pass


class Base3D(Paced, ThreeDScene):
    pass


# ---------------- 장면 0: Day 4 복습 (head 하나) ----------------
class Day4Recap(Base):
    def construct(self):
        title = kt("Day 5 · Causal Multi-Head Attention", 48)
        sub = kt("교재 3.5.2~3.6 · 예시 문장 \"이 영화 정말 재밌다\"", 28, GREY_B).next_to(title, DOWN, 0.4)
        self.play(FadeIn(title, shift=UP * 0.2), FadeIn(sub))
        self.wait(2.5)
        self.play(FadeOut(title), FadeOut(sub))

        self.play(*self.cap("먼저 Day 4 복습: head 하나의 attention (아래 숫자는 이 영상의 예시 값)"))
        Qg = grid(T, D, 0.78, label=lambda r, c: f"{QR[r, c]:.2f}", fs=17).move_to([-3.6, 0.7, 0])
        Kg = grid(T, D, 0.78, label=lambda r, c: f"{KR[r, c]:.2f}", fs=17).move_to([3.6, 0.7, 0])
        ql = VGroup(*[kt(TOK[r], 20, GREY_B).next_to(Qg[r], LEFT, 0.2) for r in range(T)])
        kl = VGroup(*[kt(TOK[r], 20, GREY_B).next_to(Kg[r], LEFT, 0.2) for r in range(T)])
        qt = kt("Q (찾는 것)", 26, POS).next_to(Qg, UP, 0.25)
        ktt = kt("K (맞춰 보는 표시)", 26, TEAL).next_to(Kg, UP, 0.25)
        self.play(FadeIn(Qg), FadeIn(Kg), FadeIn(ql), FadeIn(kl), FadeIn(qt), FadeIn(ktt), run_time=1.4)
        self.hold(1)

        qr = SurroundingRectangle(Qg[2], color=POS, buff=0.04)
        kr = SurroundingRectangle(Kg[1], color=TEAL, buff=0.04)
        self.play(*self.cap("점수 한 칸 (query 정말, key 영화) = 정말의 Q 줄 · 영화의 K 줄"), Create(qr), Create(kr))
        self.hold(0.5)
        terms = " + ".join(f"({QR[2, i]:.2f})({KR[1, i]:.2f})" for i in range(D))
        eq1 = kt(f"{terms} = {TERMS.sum():.2f}", 26).move_to([0, -1.7, 0])
        if eq1.width > 13:
            eq1.scale_to_fit_width(13)
        self.play(*self.cap("같은 칸끼리 곱해서 모두 더한다 (내적)"), Write(eq1), run_time=2)
        self.hold(1.5)
        eq2 = kt(f"÷ √D = ÷ √4 = ÷ 2  →  점수 {TERMS.sum() / 2:.2f}", 28, POS).next_to(eq1, DOWN, 0.35)
        self.play(*self.cap("그리고 √D로 나눈다 (D = 칸 수 4)"), FadeIn(eq2, shift=UP * 0.1))
        self.hold(1)
        self.play(*self.cap("왜 나누나: 칸이 많을수록 곱의 합이 커지고, softmax가 한 칸에 몰려 학습이 멈춘다"))
        self.hold(1)
        self.play(FadeOut(VGroup(Qg, Kg, ql, kl, qt, ktt, qr, kr, eq1, eq2)))

        # 정말 줄 전체 → softmax
        def boxrow(vals, y, colors=None, fs=24):
            g = VGroup()
            for i, v in enumerate(vals):
                b = VGroup(RoundedRectangle(width=1.7, height=0.8, corner_radius=0.1, stroke_color=GREY_B,
                                            fill_color=colors[i] if colors else BASE, fill_opacity=1),
                           kt(v, fs))
                g.add(b)
            return g.arrange(RIGHT, buff=0.35).move_to([0.6, y, 0])

        keys = VGroup(*[kt(t, 22, GREY_B) for t in TOK])
        srow = boxrow([f"{ROW[0]:.2f}", f"{ROW[1]:.2f}", f"{ROW[2]:.2f}", "−∞"], 1.2,
                      [BASE, BASE, BASE, MASKED])
        for k, b in zip(keys, srow):
            k.next_to(b, UP, 0.15)
        sl = kt("정말 줄 점수", 22, GREY_B).next_to(srow, LEFT, 0.4)
        self.play(*self.cap("정말 줄 전체: 재밌다는 미래라서 −∞로 가린다"), FadeIn(srow), FadeIn(keys), FadeIn(sl))
        self.hold(0.5)
        erow = boxrow([f"{EXPS[0]:.2f}", f"{EXPS[1]:.2f}", f"{EXPS[2]:.2f}", "0"], -0.2)
        el = kt("e^점수", 22, GREY_B).next_to(erow, LEFT, 0.4)
        es = kt(f"합 {EXPS.sum():.2f}", 22, GREY_B).next_to(erow, RIGHT, 0.3)
        self.play(*self.cap("softmax ①: e^점수로 모두 양수로 만든다 · e^(−∞) = 0"),
                  TransformFromCopy(srow, erow), FadeIn(el))
        self.play(FadeIn(es))
        self.hold(0.5)
        wrow = boxrow([f"{w:.2f}" for w in WROW], -1.6, [w_color(w) for w in WROW])
        wl = kt("비율", 22, GREY_B).next_to(wrow, LEFT, 0.4)
        self.play(*self.cap("softmax ②: 합으로 나눠 비율로 만든다 · 줄 합 1"), TransformFromCopy(erow, wrow), FadeIn(wl))
        self.hold(1)
        self.play(FadeOut(VGroup(srow, keys, sl, erow, el, es)), VGroup(wrow, wl).animate.move_to([0.4, 2.0, 0]))

        # V 섞기
        vmax = np.abs(V1).max()
        vrows = VGroup(*[grid(1, D, 0.6, label=lambda r, c, t=t: f"{V1[t, c]:.1f}",
                              fill=lambda r, c, t=t: val_color(V1[t, c] / vmax), fs=18) for t in range(3)])
        vrows.arrange(RIGHT, buff=0.7).move_to([0.6, 0.4, 0])
        vls = VGroup(*[kt(f"V({TOK[t]}) × {WROW[t]:.2f}", 20, GREY_B).next_to(vrows[t], DOWN, 0.15)
                       for t in range(3)])
        self.play(*self.cap("V (실제로 건네줄 내용)를 비율대로 섞는다"), FadeIn(vrows), FadeIn(vls))
        self.hold(0.5)
        ctx = OUTS[0][2][2]
        res = grid(1, D, 0.6, label=lambda r, c: f"{ctx[c]:.2f}", fill=lambda r, c: val_color(ctx[c] / vmax),
                   fs=18, stroke=POS).move_to([0.6, -1.8, 0])
        rl = kt("정말의 새 벡터", 22, POS).next_to(res, LEFT, 0.3)
        self.play(*self.cap(f"새 벡터 = {WROW[0]:.2f}×V(이) + {WROW[1]:.2f}×V(영화) + {WROW[2]:.2f}×V(정말) · 영화 내용이 대부분"),
                  *[vrows[t].animate.set_opacity(0.3 + 0.7 * WROW[t]) for t in range(3)])
        flying = [vrows[t].copy() for t in range(3)]
        self.play(*[f.animate.move_to(res) for f in flying], run_time=1.4)
        self.play(*[FadeOut(f) for f in flying], FadeIn(res), FadeIn(rl), run_time=0.8)
        self.hold(1)
        self.play(*self.cap("이 계산을 token마다 하면 head 하나의 결과 표 (T × D) · 여기까지가 Day 4"))
        self.hold(1)
        self.play(*self.cap("Day 5: 이것을 head 여러 개로, batch까지 한꺼번에 계산한다"))
        self.clear_all()


# ---------------- 장면 1: 왜 head가 여럿인가 ----------------
class WhyHeads(Base):
    def construct(self):
        xs = [-4.5, -1.5, 1.5, 4.5]

        def panel(h, y):
            boxes = VGroup(*[
                VGroup(RoundedRectangle(width=1.9, height=0.8, corner_radius=0.12, stroke_color=GREY_B,
                                        fill_color=BASE, fill_opacity=1), kt(t, 30)).move_to([x, y, 0])
                for t, x in zip(TOK, xs)
            ])
            boxes[3][0].set_stroke(HEADC[h], 3)
            name = kt(f"head {h + 1}", 24, HEADC[h]).next_to(boxes[0], LEFT, 0.25)
            w = SCENE1_W[h]
            arcs = VGroup()
            for j in range(3):
                p0, p1 = boxes[3].get_top(), boxes[j].get_top()
                hgt = 0.45 + 0.35 * (3 - j)
                arcs.add(CubicBezier(p0, p0 + UP * hgt, p1 + UP * hgt, p1, color=HEADC[h],
                                     stroke_width=2 + 14 * w[j], stroke_opacity=0.25 + 0.75 * w[j]))
            pct = VGroup(*[kt(f"{round(w[j] * 100)}%", 22, HEADC[h]).next_to(boxes[j], DOWN, 0.12)
                           for j in range(4)])
            return boxes, name, arcs, pct

        self.play(*self.cap("head 하나는 비율 표를 하나만 만든다 = 문장을 보는 관점 하나"))
        self.hold()
        b1, n1, a1, p1 = panel(0, 0.9)
        self.play(*self.cap("query \"재밌다\" · head 1은 바로 앞 단어를 많이 본다 (설명용으로 정한 비율)"),
                  FadeIn(b1), FadeIn(n1))
        self.play(LaggedStart(*[Create(a) for a in a1], lag_ratio=0.3), run_time=1.6)
        self.play(FadeIn(p1))
        self.hold()
        b2, n2, a2, p2 = panel(1, -2.6)
        self.play(*self.cap("head 2는 같은 문장에서 \"영화\"(무엇이 재밌는지)를 많이 본다"), FadeIn(b2), FadeIn(n2))
        self.play(LaggedStart(*[Create(a) for a in a2], lag_ratio=0.3), run_time=1.6)
        self.play(FadeIn(p2))
        self.hold()
        self.play(*self.cap("head = W_Q · W_K · W_V 세트 하나 · 세트가 다르면 보는 관계도 다르다"))
        self.hold()
        self.play(*self.cap("어떤 head가 무엇을 볼지는 사람이 정하지 않는다 · 학습하면서 저절로 나뉜다"))
        self.hold()
        self.play(FadeOut(VGroup(b1, n1, a1, p1, b2, n2, a2, p2)))

        r1 = grid(1, 4, 0.6, fill=lambda r, c: interpolate_color(ManimColor(BASE), ManimColor(POS), 0.35 + 0.1 * c),
                  stroke=POS).move_to([-2.2, 0.6, 0])
        r2 = grid(1, 4, 0.6, fill=lambda r, c: interpolate_color(ManimColor(BASE), ManimColor(TEAL), 0.35 + 0.1 * c),
                  stroke=TEAL).move_to([2.2, 0.6, 0])
        l1 = kt("head 1 결과 4칸", 24, POS).next_to(r1, UP, 0.25)
        l2 = kt("head 2 결과 4칸", 24, TEAL).next_to(r2, UP, 0.25)
        self.play(*self.cap("multi-head: 여러 관점을 동시에 계산하고 이어 붙여 한 벡터에 담는다"),
                  FadeIn(r1), FadeIn(r2), FadeIn(l1), FadeIn(l2))
        self.hold(0.5)
        self.play(r1.animate.move_to([-1.2, -0.6, 0]), r2.animate.move_to([1.2, -0.6, 0]),
                  FadeOut(l1), FadeOut(l2), run_time=1.2)
        br = Brace(VGroup(r1, r2), DOWN, color=GREY_B)
        bt = kt("\"재밌다\"의 새 벡터 d_out = 8칸", 26, GREY_B).next_to(br, DOWN, 0.15)
        self.play(GrowFromCenter(br), FadeIn(bt))
        self.hold()
        self.play(*self.cap("head 수 × head 칸 수 = d_out  (2 × 4 = 8) · 그래서 d_out은 head 수로 나누어떨어져야 한다"))
        self.hold()
        tbl = VGroup(*[kt(s, 26, GREY_B) for s in [
            "Smoke:  64칸 = head 4개 × 16칸",
            "Basic:  192칸 = head 6개 × 32칸",
        ]]).arrange(DOWN, aligned_edge=LEFT, buff=0.25).move_to([0, -2.8, 0])
        self.play(*self.cap("과제 설정에서는 이렇게 나뉜다"), FadeIn(tbl))
        self.hold()
        self.play(FadeOut(VGroup(r1, r2, br, bt, tbl)))

        steps = VGroup(*[
            VGroup(RoundedRectangle(width=3.4, height=1.0, corner_radius=0.5, stroke_color=c, fill_color=BASE,
                                    fill_opacity=1), kt(s, 28, c))
            for s, c in [("① 나누기", POS), ("② 한 번에 계산", PURPLE), ("③ 합치기", TEAL)]
        ]).arrange(RIGHT, buff=0.7)
        arrows = VGroup(*[Arrow(steps[i].get_right(), steps[i + 1].get_left(), buff=0.1, color=GREY_B)
                          for i in range(2)])
        self.play(*self.cap("Day 5에서 할 일은 세 단계 · 숫자 계산 자체는 Day 4와 똑같다"),
                  LaggedStart(*[FadeIn(s, shift=UP * 0.2) for s in steps], lag_ratio=0.3), FadeIn(arrows))
        self.clear_all()


# ---------------- 장면 2: head 나누기 ----------------
class SplitHeads(Base):
    def construct(self):
        G = grid(T, DOUT, 0.66, label=lambda r, c: LAB[r][c], fill=lambda r, c: tok_fill(r), fs=18)
        G.move_to([0.3, 0.2, 0])
        rows = VGroup(*[kt(TOK[r], 24).next_to(G[r], LEFT, 0.25) for r in range(T)])
        cols = VGroup(*[kt(str(c), 16, GREY_B).next_to(G[0][c], DOWN, 0).shift(DOWN * (G.height + 0.12))
                        for c in range(DOUT)])
        shape = kt("(B, T, d_out) = (1, 4, 8)", 30, POS).to_edge(DOWN, buff=0.5)

        self.play(*self.cap("① 나누기 · W_query를 지난 Q: token 4개 × 8칸 (K, V도 똑같이 나눈다)"))
        self.play(LaggedStart(*[FadeIn(G[r], shift=RIGHT * 0.2) for r in range(T)], lag_ratio=0.2),
                  FadeIn(rows), FadeIn(cols), run_time=1.6)
        self.play(FadeIn(shape))
        self.play(*self.cap("칸마다 '어느 token의 몇 번째 칸'인지 적어 두었다 · 이0 = 이의 0번 칸"))
        self.hold()

        left = VGroup(*[G[r][c] for r in range(T) for c in range(D)])
        right = VGroup(*[G[r][c] for r in range(T) for c in range(D, DOUT)])
        x_cut = G[0][D][0].get_left()[0]
        cut = DashedLine([x_cut, G.get_top()[1] + 0.15, 0], [x_cut, G.get_bottom()[1] - 0.15, 0], color=WHITE)
        bl = Brace(left, UP, color=POS)
        br = Brace(right, UP, color=TEAL)
        blt = kt("head 1 · 4칸", 24, POS).next_to(bl, UP, 0.1)
        brt = kt("head 2 · 4칸", 24, TEAL).next_to(br, UP, 0.1)
        self.play(*self.cap("head 2개 × 4칸: 각 token의 8칸을 4칸씩 자른다"), Create(cut))
        self.play(GrowFromCenter(bl), GrowFromCenter(br), FadeIn(blt), FadeIn(brt),
                  Transform(shape, kt("(B, T, H, D) = (1, 4, 2, 4)", 30, POS).to_edge(DOWN, buff=0.5)))
        self.hold()
        self.play(*self.cap("큰 W_query 한 번 = head마다 작은 W_Q를 따로 둔 것과 같은 계산 · 한 번에 몰아서 할 뿐"))
        self.hold()

        rows2 = rows.copy()
        self.play(*self.cap("head 축을 token 축 앞으로 옮긴다 → head마다 (T, D) 표 한 장"),
                  FadeOut(VGroup(cut, bl, br, blt, brt, cols)))
        self.play(VGroup(left, rows).animate.shift(LEFT * 1.3), right.animate.shift(RIGHT * 1.3), run_time=1.2)
        for r in range(T):
            rows2[r].next_to(right[r * D], LEFT, 0.25)
        t1 = kt("head 1 표 (T × D = 4 × 4)", 24, POS).next_to(left, UP, 0.3)
        t2 = kt("head 2 표 (T × D = 4 × 4)", 24, TEAL).next_to(right, UP, 0.3)
        self.play(FadeIn(rows2), FadeIn(t1), FadeIn(t2),
                  Transform(shape, kt("(B, H, T, D) = (1, 2, 4, 4)", 30, POS).to_edge(DOWN, buff=0.5)))
        self.hold(0.5)
        self.play(*self.cap("두 표 모두 token 4개가 다 들어 있다 · 줄 하나 = token 하나"),
                  Circumscribe(left, color=POS), Circumscribe(right, color=TEAL), run_time=1.6)
        self.hold()
        self.play(*self.cap("Day 4 함수는 (T, D) 표를 받는 함수 · head마다 이런 표가 있어야 그대로 쓸 수 있다"))
        self.clear_all()

        self.quiz("메모리 순서 그대로 곧바로 (1, 2, 4, 4)로 자르면\nhead 1 표에는 어떤 token들이 들어갈까?")

        S = VGroup(*[
            VGroup(Square(0.4, stroke_color=GREY_B, stroke_width=1, fill_color=tok_fill(tok_of(l)), fill_opacity=1),
                   kt(l, 12)) for l in FLAT
        ])
        for cell in S:
            cell[1].move_to(cell[0])
        S.arrange(RIGHT, buff=0).move_to([0, 1.6, 0])
        self.play(*self.cap("메모리에는 칸이 한 줄로 놓여 있다: 이0 … 이7, 영0 … 영7, …"),
                  LaggedStart(*[FadeIn(c) for c in S], lag_ratio=0.02), run_time=1.6)
        self.hold()
        targets = [grid(T, D, 0.55).move_to([x, -1.5, 0]) for x in (-2.8, 2.8)]
        tl = [kt(f"head {h + 1}?", 24, HEADC[h]).next_to(targets[h], UP, 0.2) for h in range(H)]
        self.play(*self.cap("이 줄을 앞에서부터 4칸씩 그대로 채우면 (잘못된 나누기)"),
                  FadeIn(targets[0]), FadeIn(targets[1]), FadeIn(tl[0]), FadeIn(tl[1]))
        moves = []
        for i, cell in enumerate(S):
            h, r, c = i // 16, (i % 16) // 4, i % 4
            moves.append(cell.copy().animate.scale(0.55 / 0.4).move_to(targets[h][r][c][0].get_center()))
        self.play(LaggedStart(*moves, lag_ratio=0.04), run_time=3.5)
        self.hold(0.5)
        bad = [SurroundingRectangle(targets[h], color=RED, buff=0.08) for h in range(H)]
        bt = [kt(s, 24, RED).next_to(targets[h], DOWN, 0.25) for h, s in enumerate(["이·영화만", "정말·재밌다만"])]
        self.play(*self.cap("head 1 = 이·영화뿐, head 2 = 정말·재밌다뿐 → shape는 같은데 token이 섞였다"),
                  Create(bad[0]), Create(bad[1]), FadeIn(bt[0]), FadeIn(bt[1]))
        self.hold()
        self.play(*self.cap("에러도 나지 않는다 · shape만 보고는 못 찾는 실수라서 숫자로 확인해야 한다"))
        self.hold()
        self.play(*self.cap("그래서 token마다 먼저 자르고 (1, 4, 2, 4), 그다음 head 축을 앞으로 옮긴다"))
        self.clear_all()


# ---------------- 장면 2.5: 입체로 보기 ----------------
class HeadsIn3D(Base3D):
    def construct(self):
        s = 0.5
        self._shape = None

        def shape(text):
            new = self._fix(kt(text, 28, POS).to_edge(DOWN, buff=0.5))
            anims = [FadeIn(new)]
            if self._shape is not None:
                anims.append(FadeOut(self._shape))
            self._shape = new
            return anims

        def place(cells, cols, center):
            n = len(cells) // cols
            for i, sq in enumerate(cells):
                r, c = i // cols, i % cols
                sq.move_to(center + np.array([(c - (cols - 1) / 2) * s, ((n - 1) / 2 - r) * s, 0]))
            return cells

        Q = VGroup(*[Square(s, stroke_color=HEADC[c // D], stroke_width=2, fill_color=tok_fill(r), fill_opacity=0.95)
                     for r in range(T) for c in range(DOUT)])
        place(Q, DOUT, ORIGIN)
        self.play(*self.cap("입체로 보기 · Q 한 장 (T, d_out) = (4, 8) · 노랑 테두리 head 1, 초록 테두리 head 2"),
                  *shape("(B, T, d_out) = (1, 4, 8)"), FadeIn(Q))
        self.hold()
        self.move_camera(phi=62 * DEGREES, theta=-62 * DEGREES, zoom=0.95, run_time=2.5)

        left = VGroup(*[Q[r * DOUT + c] for r in range(T) for c in range(D)])
        right = VGroup(*[Q[r * DOUT + c] for r in range(T) for c in range(D, DOUT)])
        self.play(*self.cap("token마다 4칸씩 자르고"), left.animate.shift(LEFT * 0.4), right.animate.shift(RIGHT * 0.4))
        self.hold()
        self.play(*self.cap("head 축을 앞으로 → 같은 모양의 표 2장이 겹쳐 쌓인 더미"),
                  *shape("(B, H, T, D) = (1, 2, 4, 4)"),
                  left.animate.shift(RIGHT * 1.4), right.animate.shift(LEFT * 1.4 + OUT * 1.3), run_time=2)
        self.hold()
        self.play(*self.cap("더미의 장 수 = head 수 · 장 하나 = 한 head의 (T, D) 표"))
        self.begin_ambient_camera_rotation(rate=0.15)
        self.hold(2)
        self.stop_ambient_camera_rotation()
        # 회전으로 theta가 틀어지면 LEFT/RIGHT 이동이 깊이 방향으로 보여 두 더미가 겹친다
        self.move_camera(theta=-62 * DEGREES, run_time=1)

        sheets = [left, right]
        anims = []
        for h in range(H):
            for i, sq in enumerate(sheets[h]):
                r, c = i // D, i % D
                anims.append(sq.animate.set_fill(MASKED if FUTURE[r, c] else w_color(OUTS[h][1][r, c]))
                             .set_stroke(HEADC[h], 2))
        self.play(*self.cap("장마다 Q · K^T ÷ √D, mask, softmax → (T, T) 비율 표 · 진한 칸 = 많이 참고"),
                  *shape("(B, H, T, T) = (1, 2, 4, 4)"), *anims, run_time=1.6)
        self.hold()

        stack = VGroup(left, right)
        stack2 = stack.copy()
        anims = []
        for h in range(H):
            for i, sq in enumerate(stack2[h]):
                r, c = i // D, i % D
                anims.append(sq.animate.set_fill(MASKED if FUTURE[r, c] else w_color(OUTS2[h][1][r, c])))
        self.move_camera(zoom=0.8, run_time=1)
        self.play(*self.cap("문장이 2개 (batch 2)면 더미가 하나 더 생긴다"),
                  *shape("(B, H, T, T) = (2, 2, 4, 4)"),
                  stack.animate.shift(LEFT * 2.6), stack2.animate.shift(RIGHT * 2.6), run_time=1.6)
        self.play(*anims, run_time=0.8)
        self.hold()
        frames = VGroup(*[
            Rectangle(width=D * s + 0.16, height=T * s + 0.16, stroke_color=PURPLE, stroke_width=4)
            .move_to(sh.get_center()) for st in (stack, stack2) for sh in st
        ])
        self.play(*self.cap("Day 4 함수는 마지막 두 축 (T, T)만 본다 → 4장 모두를 한 번의 호출로 동시에"),
                  LaggedStart(*[Create(f) for f in frames], lag_ratio=0.1), run_time=1.6)
        self.hold()
        self.play(*self.cap("앞의 (B, H)는 '몇 장인지'일 뿐 · 장끼리는 섞이지 않는다 (head 1 표는 head 2를 모른다)"))
        self.hold()
        self.play(FadeOut(frames), FadeOut(stack2), stack.animate.shift(RIGHT * 2.6), run_time=1.2)
        self.move_camera(zoom=0.95, run_time=1)

        C = [OUTS[h][2] for h in range(H)]
        vmax = max(np.abs(c).max() for c in C)
        anims = [sq.animate.set_fill(val_color(C[h][i // D, i % D] / vmax)) for h in range(H)
                 for i, sq in enumerate(sheets[h])]
        self.play(*self.cap("결과 context_vec도 장마다 (T, D) 한 장"), *shape("(B, H, T, D) = (1, 2, 4, 4)"),
                  *anims, run_time=1.4)
        self.hold()
        self.play(*self.cap("③ 합치기: 더미를 다시 옆으로 펼쳐 붙인다 · token마다 head 1의 4칸 + head 2의 4칸"),
                  *shape("(B, T, d_out) = (1, 4, 8)"),
                  left.animate.shift(LEFT * 1.0), right.animate.shift(RIGHT * 1.0 + IN * 1.3), run_time=2)
        self.move_camera(phi=0, theta=-90 * DEGREES, zoom=1, run_time=2)
        self.play(*self.cap("다음 장면부터는 이 움직임을 숫자로 하나씩 본다"))
        self.clear_all()


# ---------------- 장면 3: 한 번에 계산 · mask · softmax · dropout ----------------
class OneCall(Base):
    def construct(self):
        sc = 0.8
        S = [OUTS[h][0] for h in range(H)]
        W = [OUTS[h][1] for h in range(H)]
        G = [grid(T, T, sc, label=lambda r, c, h=h: f"{S[h][r, c]:.1f}", fs=22).move_to([x, -0.5, 0])
             for h, x in enumerate((-3.4, 3.4))]
        heads_t = [kt(f"head {h + 1}", 26, HEADC[h]).next_to(G[h], UP, 0.55) for h in range(H)]
        keys = [VGroup(*[kt(TOK[c], 16, GREY_B).next_to(G[h][0][c], UP, 0.1) for c in range(T)]) for h in range(H)]
        qrows = VGroup(*[kt(TOK[r], 20, GREY_B).next_to(G[0][r], LEFT, 0.2) for r in range(T)])
        shape = kt("점수 (B, H, T, T) = (1, 2, 4, 4)", 28, POS).to_edge(DOWN, buff=0.4)

        self.play(*self.cap("② 한 번에 계산 · head마다 점수표 = Q · K^T ÷ √D"))
        self.play(FadeIn(G[0]), FadeIn(G[1]), FadeIn(heads_t[0]), FadeIn(heads_t[1]),
                  FadeIn(keys[0]), FadeIn(keys[1]), FadeIn(qrows), FadeIn(shape), run_time=1.4)
        self.hold()
        self.play(*self.cap("여기서 D는 head_dim = 4 · d_out 8이 아니다 (head 하나의 칸 수로 나눈다)"))
        self.hold()
        self.play(*self.cap("줄 = query (보는 쪽), 칸 = key (보이는 쪽) · (i, j) = i가 j를 얼마나 볼지의 점수"))
        self.hold()
        self.play(*self.cap("Day 4 함수는 마지막 두 축만 계산 · 앞의 B, H 축은 '몇 장'일 뿐"),
                  Circumscribe(G[0], color=POS), Circumscribe(G[1], color=TEAL), run_time=1.6)
        self.play(*self.cap("그래서 head마다 반복하지 않고 함수를 한 번만 호출하면 두 장이 함께 계산된다"))
        self.hold()

        M = grid(CTX, CTX, 0.36, label=lambda r, c: "1" if c > r else "0",
                 fill=lambda r, c: "#5A2A2A" if c > r else BASE, fs=14).move_to([0, -0.3, 0])
        ml = kt("mask 6 × 6", 20, GREY_B).next_to(M, UP, 0.2)
        self.play(*self.cap("생성자가 미리 만들어 둔 mask: context_length 6 × 6 · 대각선 위(미래)가 1"),
                  FadeIn(M), FadeIn(ml))
        self.hold()
        self.play(*self.cap("mask는 학습하는 값이 아닌 고정 표 · buffer로 등록해 모델과 함께 GPU로 옮겨지게 한다"))
        self.hold()
        crop = VGroup(*[M[r][c] for r in range(T) for c in range(T)])
        rest = VGroup(*[M[r][c] for r in range(CTX) for c in range(CTX) if r >= T or c >= T])
        cr = SurroundingRectangle(crop, color=POS, buff=0.04)
        self.play(*self.cap("입력은 context_length보다 짧을 수 있다 · 길이 T = 4만큼 [:T, :T]로 잘라 쓴다"),
                  Create(cr), rest.animate.set_opacity(0.2))
        self.hold()
        self.play(*self.cap("대각선(자기 자신)은 0 · 자기 자신까지 가리면 첫 token은 볼 것이 하나도 없다"))
        self.hold()

        self.play(*self.cap("1인 칸(미래)의 점수를 softmax 전에 −∞로 바꾼다"))
        flies = [crop.copy() for _ in range(H)]
        self.play(*[f.animate.scale(sc / 0.36).move_to(G[h].get_center()).set_opacity(0.6)
                    for h, f in enumerate(flies)], run_time=1.4)
        anims = []
        for h in range(H):
            for r in range(T):
                for c in range(T):
                    if FUTURE[r, c]:
                        anims += [Transform(G[h][r][c][1], kt("−∞", 22, RED).move_to(G[h][r][c][0])),
                                  G[h][r][c][0].animate.set_fill(MASKED)]
        self.play(FadeOut(flies[0]), FadeOut(flies[1]), FadeOut(VGroup(M, ml, cr)), *anims, run_time=1.2)
        self.hold()
        self.play(*self.cap("mask 한 장을 두 head가 같이 쓴다 · 마지막 두 축만 맞으면 모든 장에 똑같이 적용된다"))
        self.hold()

        anims = []
        for h in range(H):
            for r in range(T):
                for c in range(T):
                    anims += [Transform(G[h][r][c][1], kt(f"{W[h][r, c]:.2f}", 22,
                                                          GREY_B if FUTURE[r, c] else WHITE).move_to(G[h][r][c][0])),
                              G[h][r][c][0].animate.set_fill(w_color(W[h][r, c]))]
        sums = VGroup(*[kt("합 1", 18, GREY_B).next_to(G[h][r], RIGHT, 0.12) for h in range(H) for r in range(T)])
        self.play(*self.cap("softmax: 줄마다 합 1 · e^(−∞) = 0이라 미래 칸은 0"), *anims,
                  Transform(shape, kt("attention 가중치 (B, H, T, T) = (1, 2, 4, 4)", 28, POS)
                            .to_edge(DOWN, buff=0.4)), run_time=1.6)
        self.play(FadeIn(sums))
        self.hold()
        self.play(*self.cap("같은 문장인데 두 head의 비율 표가 다르다 · 재밌다 줄: head 1은 '이'를, head 2는 자기 자신을 가장 많이 본다"))
        self.hold()

        self.play(FadeOut(sums))
        self.play(*self.cap("학습 때만 dropout (p = 0.5 예시): head 1 비율 일부를 0으로, 남은 칸은 × 2"))
        saved = [[G[0][r][c][1].copy() for c in range(T)] for r in range(T)]
        anims = []
        for r in range(T):
            for c in range(T):
                if FUTURE[r, c]:
                    continue
                cell = G[0][r][c]
                if (r, c) in DROP:
                    anims += [Transform(cell[1], kt("0", 22, RED).move_to(cell[0])),
                              cell[0].animate.set_fill(BASE).set_stroke(RED, 3)]
                else:
                    anims += [Transform(cell[1], kt(f"{2 * W[0][r, c]:.2f}", 22, POS).move_to(cell[0]))]
        self.play(*anims, run_time=1.4)
        self.hold()
        self.play(*self.cap("특정 token에만 기대지 않게 하는 장치 · × 2는 평균 크기를 맞추려는 것 (1 ÷ (1 − 0.5))"))
        self.hold()
        anims = []
        for r in range(T):
            for c in range(T):
                if FUTURE[r, c]:
                    continue
                cell = G[0][r][c]
                anims += [Transform(cell[1], saved[r][c]), cell[0].animate.set_stroke(GREY_B, 1.5)]
        self.play(*self.cap("평가·생성 때는 dropout을 끈다 · 돌려주는 attention 가중치는 dropout 전 값"),
                  *anims, run_time=1.2)
        self.clear_all()


# ---------------- 장면 4: head 합치기 · contiguous · out_proj ----------------
class MergeHeads(Base):
    def construct(self):
        C = [OUTS[h][2] for h in range(H)]
        vmax = max(np.abs(c).max() for c in C)
        G = [grid(T, D, 0.55, fill=lambda r, c, h=h: val_color(C[h][r, c] / vmax), stroke=HEADC[h])
             .move_to([x, 1.0, 0]) for h, x in enumerate((-3.0, 3.0))]
        gl = [VGroup(*[kt(TOK[r], 20, GREY_B).next_to(G[h][r], LEFT, 0.2) for r in range(T)]) for h in range(H)]
        gt = [kt(f"head {h + 1} 결과", 24, HEADC[h]).next_to(G[h], UP, 0.25) for h in range(H)]
        shape = kt("(B, H, T, D) = (1, 2, 4, 4)", 28, POS).to_edge(DOWN, buff=0.4)
        self.play(*self.cap("③ 합치기 · head마다 나온 결과 (context_vec)를 token마다 8칸으로 되돌려야 한다"),
                  *[FadeIn(m) for m in (*G, *gl, *gt)], FadeIn(shape))
        self.hold()
        self.quiz("transpose(1, 2)로 축만 되돌리고\n곧바로 (1, 4, 8)로 view하면 어떻게 될까?")

        def block(h, t):
            cells = VGroup(*[Square(0.36, stroke_color=HEADC[h], stroke_width=1.5,
                                    fill_color=val_color(C[h][t, d] / vmax), fill_opacity=1) for d in range(D)])
            cells.arrange(RIGHT, buff=0)
            lab = kt(f"h{h + 1}·{TOK[t]}", 14, HEADC[h]).next_to(cells, DOWN, 0.1)
            return VGroup(cells, lab)

        B = [block(k // T, k % T) for k in range(H * T)]
        slots = VGroup(*[b.copy() for b in B]).arrange(RIGHT, buff=0.08).move_to([0, -1.6, 0])
        for k in range(H * T):
            B[k].move_to(slots[k])
        self.play(*self.cap("메모리에는 head 1의 4줄 다음에 head 2의 4줄이 이어져 놓여 있다"),
                  LaggedStart(*[ReplacementTransform(G[k // T][k % T].copy(), B[k]) for k in range(H * T)],
                              lag_ratio=0.15), run_time=2.2)
        self.hold()

        arrows = VGroup()
        for a, b in zip(READ, READ[1:]):
            p0, p1 = B[a][0].get_top(), B[b][0].get_top()
            ang = -PI / 2 if p1[0] > p0[0] else PI / 2
            arrows.add(CurvedArrow(p0 + UP * 0.05, p1 + UP * 0.05, angle=ang, color=PURPLE, stroke_width=2.5,
                                   tip_length=0.15))
        self.play(*self.cap("transpose는 메모리를 옮기지 않고 '읽는 순서'만 바꾼다 → (1, 4, 2, 4)"),
                  Transform(shape, kt("(B, T, H, D) = (1, 4, 2, 4)", 28, POS).to_edge(DOWN, buff=0.4)))
        self.play(LaggedStart(*[Create(a) for a in arrows], lag_ratio=0.35), run_time=3)
        self.hold()
        self.play(*self.cap("token 순서로 읽으려면 h1·이 → h2·이 → h1·영화 … 이렇게 건너뛰어야 한다"))
        self.hold()
        self.play(*self.cap("view는 이어진 메모리를 다시 자르기만 할 수 있어서 이 상태에서는 에러가 난다"))
        self.hold()

        self.play(*self.cap("contiguous(): 읽는 순서대로 메모리를 새로 복사해 줄 세운다"), FadeOut(arrows))
        self.play(*[B[k].animate.move_to(slots[READ.index(k)]) for k in range(H * T)], run_time=2.2)
        self.hold()

        self.play(FadeOut(VGroup(*G, *gl, *gt)))
        X0 = -3.2
        targets = []
        for k in range(H * T):
            sl = READ.index(k)
            r, half = sl // 2, sl % 2
            targets.append(np.array([X0 - 1.0 + 2.0 * half, 1.3 - 0.5 * r, 0]))
        rl = VGroup(*[kt(TOK[r], 20, GREY_B).move_to([X0 - 2.6, 1.3 - 0.5 * r, 0]) for r in range(T)])
        self.play(*self.cap("이제 view로 (1, 4, 8): token마다 head 1의 4칸 + head 2의 4칸"),
                  *[B[k][1].animate.set_opacity(0) for k in range(H * T)],
                  *[B[k][0].animate.scale(0.5 / 0.36).move_to(targets[k]) for k in range(H * T)],
                  Transform(shape, kt("(B, T, d_out) = (1, 4, 8)", 28, POS).to_edge(DOWN, buff=0.4)),
                  run_time=1.8)
        self.play(FadeIn(rl))
        self.hold()

        vo = np.abs(OUT1).max()
        O = grid(T, DOUT, 0.5, fill=lambda r, c: val_color(OUT1[r, c] / vo)).move_to([3.2, 0.55, 0])
        arr = Arrow([-0.9, 0.55, 0], [0.7, 0.55, 0], color=GREY_B, buff=0)
        al = kt("out_proj", 22, PURPLE).next_to(arr, UP, 0.1)
        row0 = [c for k in (0, 4) for c in B[k][0]]
        fan = VGroup(*[Line(c.get_center(), O[0][0][0].get_center(), stroke_width=1.5, color=PURPLE,
                            stroke_opacity=0.6) for c in row0])
        self.play(*self.cap("out_proj (8 → 8): 두 head의 결과를 섞어 token마다 하나의 벡터로"),
                  GrowArrow(arr), FadeIn(al))
        self.play(FadeIn(O[0][0]), LaggedStart(*[Create(l) for l in fan], lag_ratio=0.1), run_time=1.4)
        self.play(*self.cap("출력 한 칸은 8칸 전부 (head 1 4칸 + head 2 4칸)의 가중합 · 이 표도 학습된다"))
        self.hold()
        self.play(FadeOut(fan), LaggedStart(*[FadeIn(c) for row in O for c in row], lag_ratio=0.02), run_time=1.6)
        self.play(*self.cap("attention 안에서 head끼리 정보가 섞이는 곳은 여기 out_proj뿐이다"))
        self.hold()
        self.play(*self.cap("입력과 출력의 shape가 같다 (1, 4, 8) · 그래서 블록을 여러 층 쌓을 수 있다"))
        self.clear_all()


# ---------------- 장면 5: causal 검증과 정리 ----------------
class CausalCheck(Base):
    def construct(self):
        xs = [-4.5, -1.5, 1.5, 4.5]
        boxes = VGroup(*[
            VGroup(RoundedRectangle(width=1.9, height=0.8, corner_radius=0.12, stroke_color=GREY_B,
                                    fill_color=BASE, fill_opacity=1), kt(t, 30)).move_to([x, 1.9, 0])
            for t, x in zip(TOK, xs)
        ])
        vo = max(np.abs(OUT1).max(), np.abs(OUT2).max())
        O = grid(T, DOUT, 0.55, fill=lambda r, c: val_color(OUT1[r, c] / vo)).move_to([0.4, -1.2, 0])
        rl = VGroup(*[kt(f"{TOK[r]} 출력", 20, GREY_B).next_to(O[r], LEFT, 0.25) for r in range(T)])
        self.play(*self.cap("마지막 확인 · multi-head attention의 출력: token마다 8칸"),
                  FadeIn(boxes), FadeIn(O), FadeIn(rl))
        self.hold()
        self.quiz("마지막 token \"재밌다\"를 다른 단어로 바꾸면\n앞 3개 token의 출력도 바뀔까?")

        new_box = VGroup(RoundedRectangle(width=1.9, height=0.8, corner_radius=0.12, stroke_color=RED, stroke_width=3,
                                          fill_color=BASE, fill_opacity=1), kt("별로다", 30, RED)).move_to(boxes[3])
        self.play(*self.cap("미래 token만 바꿔 본다: 재밌다 → 별로다"), Transform(boxes[3], new_box))
        self.play(*[O[3][c][0].animate.set_fill(val_color(OUT2[3, c] / vo)) for c in range(DOUT)],
                  Indicate(O[3], color=RED, scale_factor=1.05), run_time=1.4)
        marks = VGroup(*[kt("그대로", 22, GREEN).next_to(O[r], RIGHT, 0.25) for r in range(3)],
                       kt("바뀜", 22, RED).next_to(O[3], RIGHT, 0.25))
        self.play(*self.cap("앞 3줄은 그대로, 바뀐 건 마지막 줄뿐 → mask가 미래 정보를 완전히 막는다"),
                  LaggedStart(*[FadeIn(m) for m in marks], lag_ratio=0.25))
        self.hold()
        self.play(*self.cap("mask를 잘못 걸면 앞 줄도 함께 바뀐다 · 과제 테스트도 이렇게 mask가 진짜 작동하는지 본다"))
        self.hold()
        self.play(*self.cap("그래서 문장을 한 번에 넣어 학습해도 정답을 커닝하지 않는다 = 생성할 때와 같은 조건"))
        self.clear_all()

        title = kt("Day 5 정리", 40, POS).to_edge(UP, buff=0.6)
        items = VGroup(*[kt(s, 26) for s in [
            "1. head = 관점 하나 · 여러 head로 여러 관계를 동시에 본다 (head 수 × head 칸 = d_out)",
            "2. 나누기: token마다 d_out칸을 head 수로 자른 뒤 head 축을 앞으로",
            "3. 계산: head 축은 batch처럼 '여러 장' → Day 4 함수 한 번 호출 · mask는 [:T, :T]",
            "4. 학습 때만 attention 비율에 dropout",
            "5. 합치기: 축을 되돌리고 contiguous 후 이어 붙이기 → out_proj로 섞기",
            "6. 검증: 미래 token을 바꿔도 과거 출력은 그대로",
        ]]).arrange(DOWN, aligned_edge=LEFT, buff=0.35)
        if items.width > 13:
            items.scale_to_fit_width(13)
        items.next_to(title, DOWN, 0.6)
        self.play(FadeIn(title))
        self.play(LaggedStart(*[FadeIn(i, shift=RIGHT * 0.2) for i in items], lag_ratio=0.4), run_time=3.5)
        self.wait(8)
        self.play(FadeOut(VGroup(title, items)))

        title2 = kt("스스로 답해 보기 (selfcheck --day 5)", 36, POS).to_edge(UP, buff=0.6)
        qs = VGroup(*[kt(s, 26) for s in [
            "1. Day 4의 attention 함수를 head마다 반복 호출하지 않고 한 번에 쓸 수 있는 이유는?",
            "2. Q, K, V를 여러 head로 나누고 다시 합쳐 무엇을 얻으려 하는가?",
            "3. 미래 token을 바꿔도 과거 출력이 변하지 않는다는 검증은 무엇을 보장하는가?",
            "4. transpose 후 view 전에 contiguous()가 필요한 이유는?",
        ]]).arrange(DOWN, aligned_edge=LEFT, buff=0.45)
        if qs.width > 13:
            qs.scale_to_fit_width(13)
        qs.next_to(title2, DOWN, 0.7)
        self.play(FadeIn(title2), LaggedStart(*[FadeIn(q, shift=RIGHT * 0.2) for q in qs], lag_ratio=0.4),
                  run_time=3)
        self.wait(10)
        self.play(FadeOut(VGroup(title2, qs)))
