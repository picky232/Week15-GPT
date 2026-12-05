"""Day 5 Causal Multi-Head Attention (교재 3.5.2~3.6) Manim 애니메이션. 자막만, 화면 아래.

렌더:  manim -qh day5_multihead_attention.py Intro OneHead TwoHeads SplitCompute Merge Causal
비율표는 설명용으로 손으로 정한 값이다 (head 1 = '얼마나?', head 2 = '무엇이?').
"""
from manim import *
import numpy as np

FONT = "Apple SD Gothic Neo"
BG, BASE = "#121418", "#262A33"
POS, NEG = "#FFD666", "#58C4DD"
RED, GREEN = "#F0716A", "#8BD17C"
TOK = ["이", "영화", "정말", "재밌다"]
TOKC = ["#5B6B8C", "#6E66B8", "#2E8C78", "#B8603F"]


def kt(s, size=30, color=WHITE):
    return Text(s, font=FONT, font_size=size, color=color)


def val_color(v):
    return interpolate_color(ManimColor(BASE), ManimColor(POS if v > 0 else NEG), min(1.0, abs(v) ** 0.75))


def tok_fill(t):
    return interpolate_color(ManimColor(BASE), ManimColor(TOKC[t]), 0.85)


QC, KC, VC = "#FFD666", "#5CD0B3", "#F0716A"     # Q 노랑 · K 청록 · V 빨강 (3b1b 관례)
HC = ["#F2A65A", "#B4AEF0"]                       # head 1 주황 · head 2 보라
ROLE = ["얼마나?", "무엇이?"]
CHAPTERS = ["한 head 복습", "head 2개", "코드: 나누기와 한 번 계산", "합치기와 out_proj", "causal 확인"]
READ_BASE, READ_PER_CHAR = 1.6, 0.14

# ---------------- 설명용 숫자 ----------------
WT = [np.array([[1, 0, 0, 0], [.2, .8, 0, 0], [.1, .2, .7, 0], [.05, .10, .75, .10]]),   # head 1
      np.array([[1, 0, 0, 0], [.6, .4, 0, 0], [.1, .6, .3, 0], [.10, .60, .10, .20]])]   # head 2
FUTURE = np.triu(np.ones((4, 4)), 1).astype(bool)
S_ROW = np.array([-0.7, 0.0, 2.0, 0.0])            # head 1 재밌다 줄 점수
rng = np.random.default_rng(5)
V = [rng.uniform(-1, 1, (4, 4)) for _ in range(2)]
MIX = [WT[h][3] @ V[h] for h in range(2)]          # 재밌다의 새 벡터 (head별 4칸)

for w in WT:
    assert np.allclose(w.sum(1), 1) and np.all(w[FUTURE] == 0)
_sm = np.exp(S_ROW) / np.exp(S_ROW).sum()
assert np.allclose(_sm, WT[0][3], atol=0.005), _sm

C = 0.85  # 칸 크기


def head_fig(h):
    """head 하나의 그림: 위 K 줄, 왼쪽 Q 줄, 격자, 원(비율), 빨간 네모(mask)."""
    gx, gy = -2.6, -0.45
    cx = [gx + (j - 1.5) * C for j in range(4)]
    cy = [gy + (1.5 - i) * C for i in range(4)]
    top = VGroup(*[VGroup(kt(TOK[j], 24, TOKC[j]).move_to([cx[j], 2.6, 0]),
                          Arrow([cx[j], 2.35, 0], [cx[j], 1.95, 0], buff=0, stroke_width=3,
                                max_tip_length_to_length_ratio=0.35, color=GREY_B),
                          kt("K", 24, KC).move_to([cx[j], 1.72, 0])) for j in range(4)])
    left = VGroup(*[VGroup(kt(TOK[i], 24, TOKC[i]).move_to([gx - 3.25, cy[i], 0]),
                           Arrow([gx - 2.6, cy[i], 0], [gx - 2.15, cy[i], 0], buff=0, stroke_width=3,
                                 max_tip_length_to_length_ratio=0.35, color=GREY_B),
                           kt("Q", 24, QC).move_to([gx - 1.85, cy[i], 0])) for i in range(4)])
    grid = VGroup(*[Square(C, stroke_color=GREY_D, stroke_width=1.5).move_to([cx[j], cy[i], 0])
                    for i in range(4) for j in range(4)])
    circ, mask = {}, {}
    for i in range(4):
        for j in range(4):
            if FUTURE[i, j]:
                mask[i, j] = Square(C * 0.35, stroke_color=RED, stroke_width=3).move_to([cx[j], cy[i], 0])
            else:
                circ[i, j] = Circle(0.42 * C * np.sqrt(WT[h][i, j]) + 0.01, stroke_width=0,
                                    fill_color=HC[h], fill_opacity=0.9).move_to([cx[j], cy[i], 0])
    title = kt(f"head {h + 1} · {ROLE[h]}", 26, HC[h]).move_to([gx - 3.2, 2.6, 0])
    fig = VGroup(title, top, left, grid, VGroup(*circ.values()), VGroup(*mask.values()))
    fig.title, fig.top, fig.left, fig.grid, fig.circ, fig.mask = title, top, left, grid, circ, mask
    fig.cell = lambda i, j: grid[i * 4 + j]
    return fig


def row_nums(fig, vals, fmt="{:.2f}", size=22):
    return VGroup(*[kt(fmt.format(v), size).move_to(fig.cell(3, j)) for j, v in enumerate(vals)])


def bar(vals, s=0.45, stroke=GREY_B):
    return VGroup(*[Square(s, stroke_color=stroke, stroke_width=1.5, fill_color=val_color(v), fill_opacity=1)
                    for v in vals]).arrange(RIGHT, buff=0)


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
            name = kt(f"{self.chapter}/5  {CHAPTERS[self.chapter - 1]}", 22, GREY_B).to_corner(UL, buff=0.3)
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
            ctr = kt(f"단계 {self._k}/{self.nsteps}", 22, QC).to_corner(UR, buff=0.3).set_z_index(21)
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
        title = kt("Day 5 · Multi-Head Attention", 52)
        sub = kt("교재 3.5.2~3.6 · 과제 MultiHeadAttention.forward", 26, GREY_B).next_to(title, DOWN, 0.4)
        self.play(FadeIn(title), FadeIn(sub))
        self.wait(2.5)
        self.play(FadeOut(title), FadeOut(sub))

        boxes = VGroup(*[VGroup(RoundedRectangle(width=1.9, height=0.85, corner_radius=0.12, stroke_color=TOKC[i],
                                                 stroke_width=3), kt(TOK[i], 32))
                         for i in range(4)]).arrange(RIGHT, buff=0.5).move_to([0, -0.6, 0])
        self.step("예시 문장: 이 영화 정말 재밌다", LaggedStart(*[FadeIn(b, shift=UP * 0.2) for b in boxes],
                                                         lag_ratio=0.15))
        self.step("'재밌다'를 이해하려면 앞 단어 중 무엇을 봐야 할까?", Indicate(boxes[3], color=WHITE),
                  focus=[boxes[3]])

        def arc(j, color, label):
            a = CurvedArrow(boxes[3].get_top() + UP * 0.08, boxes[j].get_top() + UP * 0.08,
                            angle=TAU / 3 if j == 1 else TAU / 8, color=color, stroke_width=5)
            return VGroup(a, kt(label, 26, color).next_to(a, UP, 0.15))

        what, much = arc(1, HC[1], "무엇이?"), arc(2, HC[0], "얼마나?")
        self.step("무엇이 재밌나? → 영화", Create(what[0]), FadeIn(what[1]), focus=[boxes[1], boxes[3], what])
        self.step("얼마나 재밌나? → 정말", Create(much[0]), FadeIn(much[1]),
                  focus=[boxes[2], boxes[3], much, what])

        def mini(color):
            g = VGroup(*[Square(0.3, stroke_color=color, stroke_width=1.5) for _ in range(16)]).arrange_in_grid(4, 4, buff=0)
            return VGroup(g, kt("비율표", 20, color).next_to(g, DOWN, 0.12))

        one = mini(GREY_B).move_to([0, 3.05, 0])
        self.step("attention 한 번 = 비율표 한 장 = 관점 하나", FadeIn(one, scale=0.8), focus=[one])
        two = VGroup(mini(HC[0]), mini(HC[1])).arrange(RIGHT, buff=1.0).move_to([0, 3.05, 0])
        self.step("두 관점을 따로 담으려면 비율표도 두 장 → Multi-Head", ReplacementTransform(one, two),
                  focus=[two, much, what])

        road = VGroup(*[kt(f"{i + 1}. {c}", 32, WHITE if i < 2 else GREY_B) for i, c in enumerate(CHAPTERS)]) \
            .arrange(DOWN, aligned_edge=LEFT, buff=0.32).move_to([0, 0.3, 0])
        rtitle = kt("오늘 볼 순서", 30, QC).next_to(road, UP, 0.5)
        self.step("오늘 볼 순서", FadeOut(VGroup(boxes, what, much, two)),
                  FadeIn(rtitle), LaggedStart(*[FadeIn(r, shift=RIGHT * 0.2) for r in road], lag_ratio=0.15),
                  focus=[], rt=1.6)
        self.finish()


# ---------------- 1. 한 head 복습 ----------------
class OneHead(Lesson):
    chapter, nsteps = 1, 12

    def construct(self):
        f = head_fig(0)
        self.play(FadeIn(VGroup(*[t[0] for t in f.top])))   # 문장 한 줄로 시작
        qtok = VGroup(*[t[0].copy() for t in f.top])
        self.step("단어마다 W_Q를 곱해 Q를 만든다 (Q = 내가 찾는 것)",
                  *[Transform(qtok[i], f.left[i][0]) for i in range(4)],
                  *[FadeIn(VGroup(r[1], r[2])) for r in f.left], focus=[f.left, qtok], rt=1.6)
        self.step("W_K를 곱해 K를 만든다 (K = 찾힐 때 보여 주는 표시)",
                  *[FadeIn(VGroup(t[1], t[2]), shift=DOWN * 0.1) for t in f.top], focus=[f.top])
        self.step("칸 하나 = 그 줄의 Q · 그 칸의 K = 점수", Create(f.grid), focus=[f.grid, f.top, f.left, qtok])

        row = VGroup(*[f.cell(3, j) for j in range(4)], f.left[3], qtok[3])
        nums = row_nums(f, S_ROW, "{:.1f}")
        self.step("'재밌다' 줄의 점수: '정말' 칸이 가장 크다", FadeIn(nums), focus=[row, nums, f.top])
        self.step("미래 칸은 볼 수 없다 → 빨간 빈 네모 (mask)",
                  LaggedStart(*[FadeIn(m, scale=0.5) for m in f.mask.values()], lag_ratio=0.1),
                  focus=[f.grid, f[5], nums, f.top, f.left, qtok])

        w_nums = row_nums(f, WT[0][3])
        others = [c for (i, j), c in f.circ.items() if i < 3]
        self.step("softmax: 줄마다 합이 1인 비율로 바꾼다", Transform(nums, w_nums),
                  LaggedStart(*[GrowFromCenter(c) for c in others], lag_ratio=0.05),
                  focus=[f.grid, f[4], f[5], nums, f.top, f.left, qtok], rt=1.6)
        r3 = [f.circ[3, j] for j in range(4)]
        self.step("원이 클수록 많이 참고한다: 재밌다 → 정말 75%",
                  *[ReplacementTransform(nums[j], r3[j]) for j in range(4)],
                  focus=[row, *r3, nums, f.top])

        # V 패널
        vy = [1.75, 1.05, 0.35, -0.35]
        vrows = VGroup()
        for t in range(4):
            lab = VGroup(kt("V", 24, VC), kt(TOK[t], 22, TOKC[t])).arrange(RIGHT, buff=0.12)
            b = bar(V[0][t]).move_to([3.4, vy[t], 0])
            lab.next_to(b, LEFT, 0.3)
            vrows.add(VGroup(lab, b))
        self.step("W_V를 곱해 V를 만든다 (V = 실제로 건네줄 내용)",
                  LaggedStart(*[FadeIn(r, shift=LEFT * 0.2) for r in vrows], lag_ratio=0.12), focus=[vrows])

        wl = VGroup(*[kt(f"× {WT[0][3, t]:.2f}", 22, HC[0]).next_to(vrows[t], RIGHT, 0.3) for t in range(4)])
        res = bar(MIX[0], stroke=HC[0]).move_to([3.4, -1.7, 0])
        res_l = kt("재밌다의 새 벡터", 22, HC[0]).next_to(res, LEFT, 0.3)
        flying = [vrows[t][1].copy().set_opacity(max(0.25, WT[0][3, t])) for t in range(4)]
        self.add(*flying)
        self.step("재밌다의 새 벡터 = 비율대로 V를 섞은 것", FadeIn(wl), *[fl.animate.move_to(res) for fl in flying],
                  focus=[vrows, wl, row, *r3, *flying, res, res_l], rt=1.6,
                  then=[[*[FadeOut(fl) for fl in flying], FadeIn(res), FadeIn(res_l)]])

        self.step("결과 색이 '정말'의 V와 거의 같다 (75% 섞였으니까)",
                  Indicate(vrows[2][1], color=HC[0], scale_factor=1.15), Indicate(res, color=HC[0], scale_factor=1.15),
                  focus=[vrows[2], res, res_l, wl[2]])
        self.step("이 head는 '얼마나?'를 보는 관점이다", FadeIn(f.title, shift=DOWN * 0.1),
                  focus=[f.title, f[3], f[4], f[5]])
        self.step("다음: 같은 일을 하는 head를 하나 더 둔다", FadeOut(VGroup(vrows, wl, res, res_l)), focus=[])
        self.finish(fade=False)


# ---------------- 2. head 2개 ----------------
class TwoHeads(Lesson):
    chapter, nsteps = 2, 10

    def construct(self):
        f1 = head_fig(0)
        self.add(f1)                       # 1번 장면의 마지막 화면 그대로 시작
        f2 = head_fig(1)
        L, R = np.array([-3.4, 0.55, 0]), np.array([3.4, 0.55, 0])
        f2.scale(0.8).move_to(R)

        self.step("재밌다는 '무엇이?'도 알아야 한다", f1.animate.scale(0.8).move_to(L), rt=1.4)
        self.step("W_Q · W_K · W_V 세트를 하나 더 두면 head 2", FadeIn(f2, shift=LEFT * 0.3), focus=[f2], rt=1.4)

        def nums_on(f, h):
            return VGroup(*[kt(f"{WT[h][3, j]:.2f}", 20).move_to(f.cell(3, j)) for j in range(4)])

        r2 = [f2.circ[3, j] for j in range(4)]
        n2 = nums_on(f2, 1)
        row2 = VGroup(*[f2.cell(3, j) for j in range(4)], f2.left[3])
        self.step("head 2의 재밌다 줄: '영화' 60%", *[ReplacementTransform(r2[j], n2[j]) for j in range(4)],
                  focus=[row2, n2, f2.top, f2.title])
        r1 = [f1.circ[3, j] for j in range(4)]
        n1 = nums_on(f1, 0)
        row1 = VGroup(*[f1.cell(3, j) for j in range(4)], f1.left[3])
        self.step("head 1의 재밌다 줄: '정말' 75%", *[ReplacementTransform(r1[j], n1[j]) for j in range(4)],
                  focus=[row1, n1, f1.top, f1.title])
        self.step("같은 문장인데 head마다 비율표가 다르다",
                  Circumscribe(VGroup(f1.grid), color=HC[0]), Circumscribe(VGroup(f2.grid), color=HC[1]),
                  focus=[f1, f2, n1, n2], rt=1.6)

        b1 = bar(MIX[0], stroke=HC[0]).move_to([L[0], -2.2, 0])
        b2 = bar(MIX[1], stroke=HC[1]).move_to([R[0], -2.2, 0])
        self.step("head마다 V를 섞은 결과가 4칸씩 나온다", FadeIn(b1, shift=DOWN * 0.2), FadeIn(b2, shift=DOWN * 0.2),
                  focus=[b1, b2, row1, row2, n1, n2])
        joined = VGroup(b1.copy(), b2.copy()).arrange(RIGHT, buff=0).move_to([0, -2.2, 0])
        dl = kt("d_out = 8칸 = head 2개 × 4칸", 24).next_to(joined, RIGHT, 0.4)
        self.step("두 결과를 이어 붙이면 8칸 (d_out)", Transform(b1, joined[0]), Transform(b2, joined[1]),
                  FadeIn(dl), focus=[b1, b2, dl], rt=1.4)
        t1 = kt("얼마나?", 20, HC[0]).next_to(joined[0], UP, 0.15)
        t2 = kt("무엇이?", 20, HC[1]).next_to(joined[1], UP, 0.15)
        self.step("앞 4칸엔 '얼마나', 뒤 4칸엔 '무엇이'가 담긴다", FadeIn(t1), FadeIn(t2),
                  focus=[b1, b2, t1, t2, dl])
        note = VGroup(kt("주의", 26, RED),
                      kt("실제 head가 무엇을 볼지는 학습으로 정해진다", 26),
                      kt("'얼마나?'·'무엇이?'는 이해를 돕는 설명용 이름", 26, GREY_B)) \
            .arrange(DOWN, buff=0.25).move_to([0, 0.5, 0])
        box = SurroundingRectangle(note, buff=0.35, color=RED, corner_radius=0.15, fill_color=BG, fill_opacity=1)
        self.step("head의 역할은 사람이 정하지 않는다", FadeIn(VGroup(box, note), scale=0.95), focus=[box, note])
        cfg = VGroup(kt("과제 설정", 28, "#FFD666"),
                     kt("Smoke: 64칸 = head 4개 × 16칸", 28),
                     kt("Basic: 192칸 = head 6개 × 32칸", 28)).arrange(DOWN, buff=0.3).move_to([0, 0.5, 0])
        box2 = SurroundingRectangle(cfg, buff=0.35, color=GREY_B, corner_radius=0.15, fill_color=BG, fill_opacity=1)
        self.step("과제에서도 칸 수 = head 수 × head 하나의 칸 수",
                  FadeOut(VGroup(box, note)), FadeIn(VGroup(box2, cfg), scale=0.95), focus=[box2, cfg])
        self.finish()


# ================= 3~5번에서 쓰는 숫자 =================
CTXS = [WT[h] @ V[h] for h in range(2)]                 # head별 결과 (T, D)
VMAX = max(np.abs(c).max() for c in CTXS)
WO = rng.normal(0, 0.5, (8, 8))                         # out_proj (설명용)
CAT = np.concatenate(CTXS, axis=1)                      # (T, 8)
OUT = CAT @ WO
PART = [CTXS[0][3] @ WO[:4], CTXS[1][3] @ WO[4:]]       # 재밌다 줄의 head별 몫
assert np.allclose(PART[0] + PART[1], OUT[3]), "out_proj = head별 몫의 합이 아님"
OMAX = np.abs(OUT).max()
# 마지막 단어를 '별로다'로 바꾼 문장: 마지막 줄의 비율과 V만 달라진다
WT2 = [w.copy() for w in WT]
WT2[0][3] = [.05, .15, .60, .20]
WT2[1][3] = [.20, .50, .10, .20]
V2 = [v.copy() for v in V]
for h in range(2):
    V2[h][3] = rng.uniform(-1, 1, 4)
    assert np.isclose(WT2[h][3].sum(), 1)
OUT2 = np.concatenate([WT2[h] @ V2[h] for h in range(2)], axis=1) @ WO
assert np.allclose(OUT[:3], OUT2[:3]) and not np.allclose(OUT[3], OUT2[3]), "causal 확인 실패"
DROP = [(1, 0), (2, 1), (3, 0), (3, 2)]                 # head 1에서 dropout으로 지울 칸 (예시)
assert all(not FUTURE[r, c] for r, c in DROP)
# transpose 없이 바로 view하면: 메모리 순서 32칸을 16칸씩 → head 1 = 이·영화 줄만
WRONG = [[((rr * 4 + cc) // 8, (rr * 4 + cc) % 8) for cc in range(4)] for rr in range(4)]
assert [WRONG[r][0][0] for r in range(4)] == [0, 0, 1, 1]

c6 = 0.62
LP, RP = np.array([-3.3, 0.4, 0]), np.array([3.3, 0.4, 0])


def cellsq(fill, stroke, lab=None, s=c6, fs=18):
    sq = Square(s, stroke_color=stroke, stroke_width=2, fill_color=fill, fill_opacity=1)
    return VGroup(sq, kt(lab, fs, GREY_A).move_to(sq)) if lab is not None else VGroup(sq)


def rowgrid(rows):
    """rows: [[cell, ...], ...] → 줄 VGroup 묶음 (tb[r][j])."""
    return VGroup(*[VGroup(*r).arrange(RIGHT, buff=0) for r in rows]).arrange(DOWN, buff=0)


def row_labels(tb, names=None, color=None, size=20):
    names = names or TOK
    return VGroup(*[kt(n, size, color or TOKC[TOK.index(n)] if n in TOK else RED).next_to(tb[r], LEFT, 0.2)
                    for r, n in enumerate(names)])


def shape_tag(text):
    return kt(text, 26, QC).move_to([0, -2.4, 0])


def ctx_table(h):
    return rowgrid([[cellsq(val_color(CTXS[h][r, j] / VMAX), HC[h]) for j in range(4)] for r in range(4)])


# ---------------- 3. 코드: 나누기와 한 번 계산 ----------------
class SplitCompute(Lesson):
    chapter, nsteps = 3, 20

    def construct(self):
        Q = rowgrid([[cellsq(tok_fill(r), HC[j // 4], str(j)) for j in range(8)] for r in range(4)]).move_to([0.3, 0.4, 0])
        ql = row_labels(Q)
        tag = shape_tag("(B, T, d_out) = (1, 4, 8)")
        self.step("W_query를 한 번 곱하면 token마다 8칸 (Q 전체)", FadeIn(Q), FadeIn(ql), FadeIn(tag), focus=[])

        left = VGroup(*[VGroup(*Q[r][:4]) for r in range(4)])
        right = VGroup(*[VGroup(*Q[r][4:]) for r in range(4)])
        braces = VGroup(*[VGroup(b := Brace(half, UP, color=HC[h]), kt(f"head {h + 1} 몫", 22, HC[h]).next_to(b, UP, 0.1))
                          for h, half in enumerate((left, right))])
        self.step("앞 4칸은 head 1 몫, 뒤 4칸은 head 2 몫", FadeIn(braces), focus=[Q, ql, braces])
        self.step("큰 W_query 하나 = head별 W_Q를 옆으로 붙인 것", Circumscribe(left, color=HC[0]),
                  Circumscribe(right, color=HC[1]), rt=1.6)
        self.step("view(1, 4, 2, 4): 줄마다 8칸을 4칸씩 자른다", left.animate.shift(LEFT * 0.2),
                  right.animate.shift(RIGHT * 0.2), ql.animate.shift(LEFT * 0.2), braces[0].animate.shift(LEFT * 0.2), braces[1].animate.shift(RIGHT * 0.2),
                  Transform(tag, shape_tag("(B, T, H, D) = (1, 4, 2, 4)")), focus=[Q, ql, braces, tag])

        qlt = [row_labels(rowgrid([[cellsq(BG, BG) for _ in range(4)] for _ in range(4)]).move_to(p)) for p in (LP, RP)]
        ql2 = qlt[1]
        titles = VGroup(*[kt(f"head {h + 1}의 Q 표", 24, HC[h]).move_to(p + UP * 2.15) for h, p in enumerate((LP, RP))])
        self.step("transpose(1, 2): head 축을 앞으로 → head마다 표 한 장",
                  left.animate.move_to(LP), right.animate.move_to(RP), FadeOut(braces),
                  Transform(ql, qlt[0]), TransformFromCopy(ql, ql2),
                  FadeIn(titles), Transform(tag, shape_tag("(B, H, T, D) = (1, 2, 4, 4)")),
                  focus=[left, right, ql, ql2, titles, tag], rt=1.8)
        self.step("두 표 모두 token 4개가 다 들어 있다", Indicate(ql, color=WHITE), Indicate(ql2, color=WHITE),
                  focus=[left, right, ql, ql2])

        W = rowgrid([[cellsq(tok_fill(t), HC[j // 4], str(j)) for (t, j) in WRONG[r]] for r in range(4)]).move_to([0, 0.2, 0])
        wl = row_labels(W, [TOK[WRONG[r][0][0]] for r in range(4)])
        wt = kt("transpose 없이 바로 view(1, 2, 4, 4)한 head 1", 24, RED).next_to(W, UP, 0.4)
        wn = kt("이·영화 줄만 들어감", 24, RED).next_to(W, RIGHT, 0.4)
        VGroup(W, wl, wt, wn).move_to([0, 0.3, 0])
        wbox = SurroundingRectangle(VGroup(W, wl, wt, wn), buff=0.3, color=RED, corner_radius=0.12,
                                    fill_color=BG, fill_opacity=1)
        self.step("자주 하는 실수: transpose 없이 바로 view하면?", FadeIn(VGroup(wbox, W, wl, wt), scale=0.95),
                  focus=[wbox, W, wl, wt])
        self.step("head 1 표에 '이'와 '영화'만 들어간다", Indicate(wl, color=RED), FadeIn(wn),
                  focus=[wbox, W, wl, wt, wn])
        self.step("에러 없이 shape만 맞아서 더 위험하다 (head 분리 테스트가 잡는다)",
                  Circumscribe(tag, color=RED), focus=[wbox, W, wl, wt, wn, tag])

        # 점수 격자
        def score_grid(h, at):
            g = rowgrid([[cellsq(BG, HC[h]) for _ in range(4)] for _ in range(4)]).move_to(at)
            top = VGroup(*[kt(TOK[j], 18, TOKC[j]).next_to(g[0][j], UP, 0.12) for j in range(4)])
            circ, mask = {}, {}
            for i in range(4):
                for j in range(4):
                    p = g[i][j].get_center()
                    if FUTURE[i, j]:
                        mask[i, j] = Square(c6 * 0.35, stroke_color=RED, stroke_width=3).move_to(p)
                    else:
                        circ[i, j] = Circle(0.42 * c6 * np.sqrt(WT[h][i, j]) + 0.01, stroke_width=0,
                                            fill_color=HC[h], fill_opacity=0.9).move_to(p)
            return g, top, circ, mask

        SG = [score_grid(h, p) for h, p in enumerate((LP, RP))]
        stitles = VGroup(*[kt(f"head {h + 1} 점수", 24, HC[h]).move_to(p + UP * 2.15) for h, p in enumerate((LP, RP))])
        self.step("K, V도 똑같이 나눈다 → 점수표도 head마다 한 장 (Q · K)",
                  FadeOut(VGroup(wbox, W, wl, wt, wn)), ReplacementTransform(left, SG[0][0]),
                  ReplacementTransform(right, SG[1][0]), FadeIn(SG[0][1]), FadeIn(SG[1][1]),
                  ReplacementTransform(titles, stitles), Transform(tag, shape_tag("(B, H, T, T) = (1, 2, 4, 4)")),
                  focus=[], rt=1.6)

        m = [[1, 0.55], [0, 0.45]]
        orig = [SG[h][0].copy() for h in range(2)]
        sheets = [SG[h][0].copy().apply_matrix(m).move_to([0.35 * (1 - 2 * h) * -1, -0.2 + 0.9 * h, 0]) for h in range(2)]
        labels = VGroup(SG[0][1], SG[1][1], stitles, ql, ql2)
        self.step("(1, 2, 4, 4) = 4×4 표 2장이 쌓인 더미", FadeOut(labels),
                  Transform(SG[1][0], sheets[1]), Transform(SG[0][0], sheets[0]), focus=[SG[0][0], SG[1][0], tag], rt=1.8)
        call = SurroundingRectangle(VGroup(SG[0][0], SG[1][0]), buff=0.25, color=PURPLE, corner_radius=0.15)
        callt = kt("Day 4 함수 1번 호출", 24, PURPLE).next_to(call, RIGHT, 0.3)
        self.step("Day 4 함수는 마지막 두 축(4×4)만 계산 → 1번 호출로 2장 모두", Create(call), FadeIn(callt),
                  focus=[SG[0][0], SG[1][0], call, callt, tag])
        div = VGroup(*[kt("÷ √4 = ÷ 2", 24, QC).next_to(p + DOWN * 1.25, DOWN, 0.1) for p in (LP, RP)])
        self.step("함수 안에서 점수 ÷ √head_dim (d_out 8이 아니라 4)", FadeOut(call), FadeOut(callt),
                  Transform(SG[0][0], orig[0]), Transform(SG[1][0], orig[1]), FadeIn(labels),
                  focus=[], rt=1.6, then=[[FadeIn(div)]])

        M6 = rowgrid([[cellsq("#5A2A2A" if j > i else BASE, GREY_D, s=0.3) for j in range(6)] for i in range(6)]).move_to([0, 0.4, 0])
        mt = kt("mask 6×6", 22, GREY_B).next_to(M6, UP, 0.15)
        self.step("mask: context_length 6×6 한 장을 미리 만들어 둔다 (buffer)", FadeOut(div), FadeIn(M6), FadeIn(mt),
                  focus=[M6, mt])
        crop = SurroundingRectangle(VGroup(M6[0][0], M6[3][3]), buff=0, color=QC, stroke_width=4)
        self.step("[:4, :4]로 문장 길이(4)만큼 잘라 쓴다", Create(crop),
                  *[M6[i][j].animate.set_opacity(0.15) for i in range(6) for j in range(6) if i > 3 or j > 3],
                  focus=[M6, mt, crop])
        flying = []
        for h in range(2):
            for (i, j), sq in SG[h][3].items():
                f = Square(0.3 * 0.6, stroke_color=RED, stroke_width=3).move_to(M6[i][j])
                flying.append((f, sq))
        self.add(*[f for f, _ in flying])
        self.step("잘린 mask 한 장을 두 head가 같이 쓴다 (미래 칸 = −∞)",
                  *[ReplacementTransform(f, sq) for f, sq in flying], FadeOut(VGroup(M6, mt, crop)),
                  focus=[SG[0][0], SG[1][0], *[sq for _, sq in flying]], rt=1.6)
        circs = [c for h in range(2) for c in SG[h][2].values()]
        self.step("softmax: 줄마다 합 1인 비율 (원 크기)", LaggedStart(*[GrowFromCenter(c) for c in circs], lag_ratio=0.03),
                  focus=[SG[0][0], SG[1][0], *circs, *SG[0][3].values(), *SG[1][3].values()], rt=1.6)

        zeros = VGroup(*[kt("0", 22, GREY_B).move_to(SG[0][2][rc]) for rc in DROP])
        keep = [rc for rc in SG[0][2] if rc not in DROP]
        self.step("학습 때만 dropout: 비율 일부를 0으로 지운다 (p = 0.5 예시)",
                  *[FadeOut(SG[0][2][rc]) for rc in DROP], FadeIn(zeros),
                  focus=[SG[0][0], *SG[0][2].values(), *SG[0][3].values(), zeros])
        grown = {rc: SG[0][2][rc].copy().set(width=min(0.9 * c6, SG[0][2][rc].width * np.sqrt(2))) for rc in keep}
        self.step("남은 칸은 ×2 해서 전체 크기를 맞춘다 (평가 때는 끔)",
                  *[Transform(SG[0][2][rc], grown[rc]) for rc in keep],
                  focus=[SG[0][0], *SG[0][2].values(), *SG[0][3].values(), zeros])

        ctxs = [ctx_table(h).move_to(p) for h, p in enumerate((LP, RP))]
        ctitles = VGroup(*[kt(f"head {h + 1} 결과", 24, HC[h]).move_to(p + UP * 2.15) for h, p in enumerate((LP, RP))])
        self.step("비율 × V → head마다 결과 4×4 한 장씩",
                  FadeOut(zeros), *[FadeOut(c) for c in circs], *[FadeOut(VGroup(*SG[h][3].values())) for h in range(2)],
                  FadeOut(SG[0][1]), FadeOut(SG[1][1]), ReplacementTransform(SG[0][0], ctxs[0]),
                  ReplacementTransform(SG[1][0], ctxs[1]), ReplacementTransform(stitles, ctitles),
                  Transform(tag, shape_tag("(B, H, T, D) = (1, 2, 4, 4)")), focus=[], rt=1.6)
        self.finish(fade=False)


# ---------------- 4. 합치기와 out_proj ----------------
class Merge(Lesson):
    chapter, nsteps = 4, 11

    def construct(self):
        ctxs = [ctx_table(h).move_to(p) for h, p in enumerate((LP, RP))]
        labs = [row_labels(ctxs[h]) for h in range(2)]
        titles = VGroup(*[kt(f"head {h + 1} 결과", 24, HC[h]).move_to(p + UP * 2.15) for h, p in enumerate((LP, RP))])
        tag = shape_tag("(B, H, T, D) = (1, 2, 4, 4)")
        self.add(*ctxs, *labs, titles, tag)        # 3번 장면의 마지막 화면

        up = UP * 0.9
        self.step("head마다 결과: 줄 = token, 칸 = 그 head가 만든 4칸",
                  *[m.animate.shift(up) for m in (*ctxs, *labs, titles)], tag.animate.move_to([4.6, -2.4, 0]),
                  focus=[*ctxs, *labs, titles])
        ys = [-1.4 + (1.5 - r) * c6 for r in range(4)]
        ghost = VGroup(*[Rectangle(width=8 * c6, height=c6, stroke_color=GREY_C, stroke_width=1.5).move_to([0, y, 0])
                         for y in ys])
        gl = VGroup(*[kt(TOK[r], 20, TOKC[r]).next_to(ghost[r], LEFT, 0.35) for r in range(4)])
        self.step("목표: token마다 head 1의 4칸 + head 2의 4칸 = 8칸", Create(ghost), FadeIn(gl),
                  focus=[ghost, gl, *ctxs])

        mem = VGroup(*[c.copy().set_fill(opacity=0).set_stroke(opacity=0.35) for c in ctxs])
        meml = kt("메모리 속 실제 위치", 20, GREY_B).move_to([0, titles.get_y(), 0])
        self.add(mem)
        tx = [-(0.15 + 2 * c6), 0.15 + 2 * c6]
        self.step("transpose(1, 2): token 축을 다시 앞으로 (1, 4, 2, 4)",
                  *[ctxs[h][r].animate.move_to([tx[h], ys[r], 0]) for h in range(2) for r in range(4)],
                  FadeOut(VGroup(*labs)), FadeOut(ghost), FadeIn(meml), titles.animate.set_opacity(0.35),
                  Transform(tag, shape_tag("(B, T, H, D) = (1, 4, 2, 4)").move_to([4.6, -2.4, 0])),
                  focus=[*ctxs, gl, mem, meml, titles], rt=1.8)
        arrows = VGroup(*[CurvedArrow(ctxs[h][3].get_top(), mem[h][3].get_bottom(), angle=-0.6 if h == 0 else 0.6,
                                      color=HC[h], stroke_width=3) for h in range(2)])
        self.step("transpose는 읽는 순서만 바꾼다: 메모리는 아직 head별로 따로", Create(arrows),
                  focus=[ctxs[0][3], ctxs[1][3], mem, meml, arrows, gl[3]], rt=1.4)
        newmem = SurroundingRectangle(VGroup(*ctxs), buff=0.12, color=GREEN, corner_radius=0.08)
        nml = kt("새 메모리 (복사본)", 20, GREEN).next_to(newmem, RIGHT, 0.3)
        self.step("contiguous(): 이 순서대로 새로 복사해 줄 세운다", FadeOut(arrows), FadeOut(mem), FadeOut(meml),
                  FadeOut(titles), Create(newmem), FadeIn(nml), focus=[*ctxs, gl, newmem, nml])
        err = kt("contiguous 없이 view → RuntimeError", 24, RED).next_to(newmem, UP, 0.5)
        self.step("contiguous() 없이 바로 view하면 RuntimeError가 난다", FadeIn(err, shift=DOWN * 0.1),
                  focus=[*ctxs, gl, newmem, err])
        gx = [-2 * c6, 2 * c6]
        self.step("view(1, 4, 8): 붙여서 token마다 8칸", FadeOut(err), FadeOut(newmem), FadeOut(nml),
                  *[ctxs[h][r].animate.move_to([gx[h], ys[r], 0]) for h in range(2) for r in range(4)],
                  Transform(tag, shape_tag("(B, T, d_out) = (1, 4, 8)").move_to([4.6, -2.4, 0])),
                  focus=[*ctxs, gl, tag])
        merged = VGroup(*ctxs, gl)
        br = VGroup(*[VGroup(b := Brace(ctxs[h], UP, color=HC[h]), kt(f"head {h + 1}", 20, HC[h]).next_to(b, UP, 0.08))
                      for h in range(2)])
        self.step("아직 head 1 칸과 head 2 칸은 서로 섞이지 않았다", FadeIn(br), focus=[merged, br])

        # out_proj
        self.step("out_proj: 8칸 전부를 섞는 학습되는 표 (8×8)", FadeOut(br), FadeOut(tag),
                  merged.animate.move_to([-2.4, 1.2, 0]), focus=[], rt=1.2)
        row3 = VGroup(ctxs[0][3], ctxs[1][3])
        outrow = bar(OUT[3] / OMAX, s=0.4).move_to([3.9, 1.75, 0])
        outl = kt("재밌다 출력", 20, GREY_B).next_to(outrow, UP, 0.15)
        fan = VGroup(*[Line(cell.get_top(), outrow[0].get_left(), stroke_width=1.5, color=GREY_B, stroke_opacity=0.7)
                       for cell in [*ctxs[0][3], *ctxs[1][3]]])
        self.focus(row3, gl[3], outrow, outl, fan)
        self.play(self.dim.animate.set_fill(opacity=0.8), Create(fan), FadeIn(outrow), FadeIn(outl), run_time=1.4)
        self._t0 = self._now()

        y1, y2, y3 = -0.75, -1.55, -2.4
        p1 = ctxs[0][3].copy()
        p2 = ctxs[1][3].copy()
        t1 = kt("× W_o 위 4줄", 20, HC[0]).move_to([-1.2, y1, 0])
        t2 = kt("× W_o 아래 4줄", 20, HC[1]).move_to([-1.2, y2, 0])
        b1 = bar(PART[0] / OMAX, s=0.4, stroke=HC[0]).move_to([2.7, y1, 0])
        b2 = bar(PART[1] / OMAX, s=0.4, stroke=HC[1]).move_to([2.7, y2, 0])
        plus = kt("+", 30).next_to(b2, LEFT, 0.25).shift(DOWN * 0.42)
        bs = bar(OUT[3] / OMAX, s=0.4).move_to([2.7, y3, 0])
        sl = kt("= 출력과 같다", 20).next_to(bs, RIGHT, 0.3)
        self.step("out_proj = head 1 몫 + head 2 몫을 더한 것과 같다", FadeOut(fan),
                  p1.animate.move_to([-3.6, y1, 0]), p2.animate.move_to([-3.6, y2, 0]),
                  focus=[row3, gl[3], outrow, outl, p1, p2, t1, t2, b1, b2, plus, bs, sl], rt=1.2,
                  then=[[FadeIn(t1), FadeIn(t2)], [FadeIn(b1, shift=RIGHT * 0.2), FadeIn(b2, shift=RIGHT * 0.2)],
                        [FadeIn(plus), FadeIn(bs), FadeIn(sl)], [Indicate(bs, color=WHITE), Indicate(outrow, color=WHITE)]])
        io = kt("입력 (1, 4, 8) → 출력 (1, 4, 8)", 28, QC).move_to([2.6, 2.85, 0])
        self.step("출력이 입력과 같은 모양 → 블록을 여러 층 쌓을 수 있다", FadeIn(io, shift=DOWN * 0.1),
                  focus=[io, outrow, outl])
        self.finish()


# ---------------- 5. causal 확인 ----------------
class Causal(Lesson):
    chapter, nsteps = 5, 8

    def construct(self):
        boxes = VGroup(*[VGroup(RoundedRectangle(width=1.7, height=0.75, corner_radius=0.12, stroke_color=TOKC[i],
                                                 stroke_width=3), kt(TOK[i], 28))
                         for i in range(4)]).arrange(RIGHT, buff=0.4).move_to([-1.6, 2.5, 0])
        O = VGroup(*[bar(OUT[r] / OMAX, s=0.5) for r in range(4)]).arrange(DOWN, buff=0.12).move_to([-1.6, -0.2, 0])
        ol = VGroup(*[kt(f"{TOK[r]} 출력", 20, TOKC[r]).next_to(O[r], LEFT, 0.3) for r in range(4)])
        self.step("확인: 마지막 단어를 바꾸면 앞 단어들의 출력도 바뀔까?", FadeIn(boxes), FadeIn(O), FadeIn(ol),
                  focus=[], extra=3.0)
        new = VGroup(RoundedRectangle(width=1.7, height=0.75, corner_radius=0.12, stroke_color=RED, stroke_width=3),
                     kt("별로다", 28, RED)).move_to(boxes[3])
        self.step("'재밌다'를 '별로다'로 바꿔 본다", Transform(boxes[3], new), focus=[boxes])
        O2 = bar(OUT2[3] / OMAX, s=0.5).move_to(O[3])
        marks = VGroup(*[kt("그대로", 22, GREEN).next_to(O[r], RIGHT, 0.3) for r in range(3)],
                       kt("바뀜", 22, RED).next_to(O[3], RIGHT, 0.3))
        self.step("다시 계산하면 바뀐 건 마지막 줄뿐", Transform(O[3], O2), FadeIn(marks),
                  focus=[O, ol, marks, boxes])

        g = rowgrid([[cellsq(BG, HC[0], s=0.62) for _ in range(4)] for _ in range(4)]).move_to([4.7, -0.3, 0])
        gtop = VGroup(*[kt(TOK[j] if j < 3 else "별로다", 18, TOKC[j] if j < 3 else RED).next_to(g[0][j], UP, 0.1)
                        for j in range(4)])
        gl = VGroup(*[kt(TOK[i] if i < 3 else "별로다", 18, TOKC[i] if i < 3 else RED).next_to(g[i], LEFT, 0.15)
                      for i in range(4)])
        marks2 = VGroup(*[Square(0.62 * 0.35, stroke_color=RED, stroke_width=3).move_to(g[i][j])
                          for i in range(4) for j in range(4) if FUTURE[i, j]])
        col = SurroundingRectangle(VGroup(g[0][3], g[2][3]), buff=0.04, color=QC, stroke_width=4)
        self.step("앞 단어들은 mask 때문에 마지막 단어를 0%로 본다", FadeIn(VGroup(g, gtop, gl, marks2)),
                  focus=[g, gtop, gl, marks2, col, O[:3], marks[:3]], then=[[Create(col)]])
        test = kt("test_changing_future_does_not_change_past", 24, QC).move_to([0, -2.4, 0])
        self.step("과제 테스트가 바로 이것을 검사한다", FadeIn(test, shift=UP * 0.1), focus=[test, O, marks])
        self.step("그래서 문장 전체를 한 번에 넣어 학습해도 정답을 미리 보지 않는다",
                  Indicate(col, color=QC), focus=[g, gtop, gl, marks2, col, O, marks])

        self._wait_read()
        self.play(FadeOut(VGroup(boxes, O, ol, marks, g, gtop, gl, marks2, col, test)), self.focus(), run_time=0.8)
        items = VGroup(*[kt(s, 28) for s in [
            "1. head = 관점 하나 · 칸 수 = head 수 × head 하나의 칸 수",
            "2. 나누기: 8칸을 4칸씩 자르고(view) head 축을 앞으로(transpose)",
            "3. 계산: Day 4 함수 1번 호출 · mask는 [:T, :T] · 학습 때만 dropout",
            "4. 합치기: 축을 되돌리고 contiguous 후 view → out_proj로 섞기",
            "5. 검증: 미래 단어를 바꿔도 앞 출력은 그대로",
        ]]).arrange(DOWN, aligned_edge=LEFT, buff=0.38).move_to([0, 0.3, 0])
        it = kt("Day 5 정리", 34, QC).next_to(items, UP, 0.5)
        self.step("정리", FadeIn(it), LaggedStart(*[FadeIn(i, shift=RIGHT * 0.2) for i in items], lag_ratio=0.3),
                  rt=3, extra=8)
        qs = VGroup(*[kt(s, 26) for s in [
            "1. Day 4 attention 함수를 head마다 반복하지 않고 한 번에 쓸 수 있는 이유는?",
            "2. Q, K, V를 여러 head로 나누고 다시 합쳐 무엇을 얻으려 하는가?",
            "3. 미래 token을 바꿔도 과거 출력이 변하지 않는다는 검증은 무엇을 보장하는가?",
            "4. transpose 후 view 전에 contiguous()가 필요한 이유는?",
        ]]).arrange(DOWN, aligned_edge=LEFT, buff=0.45).move_to([0, 0.2, 0])
        qt = kt("스스로 답해 보기 (selfcheck --day 5)", 34, QC).next_to(qs, UP, 0.5)
        self.step("스스로 답해 보기", FadeOut(VGroup(items, it)), FadeIn(qt),
                  LaggedStart(*[FadeIn(q, shift=RIGHT * 0.2) for q in qs], lag_ratio=0.3), rt=3, extra=10)
        self.finish()
