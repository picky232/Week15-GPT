"""Day 5 Multi-Head Attention 새 스타일 샘플 (0~2번: 질문 · 한 head 복습 · head 2개).

렌더:  manim -qh day5_sample.py Intro OneHead TwoHeads
비율표는 설명용으로 손으로 정한 값이다 (head 1 = '얼마나?', head 2 = '무엇이?').
"""
from manim import *
import numpy as np

from day5_multihead_attention import kt, BG, BASE, RED, TOK, TOKC, val_color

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
        self.step("오늘 볼 순서 (이번 샘플은 1~2번)", FadeOut(VGroup(boxes, what, much, two)),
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
