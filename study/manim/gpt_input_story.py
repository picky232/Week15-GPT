"""GPT 입력이 만들어지는 과정 (교재 2.6~2.8) Manim 애니메이션.

렌더:  manim -qh gpt_input_story.py SlidingWindow TensorStory
값은 모두 예시 값이고, Smoke 설정(B=4, T=32, D=64)을 따른다.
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
GRID = "#3A3F4A"


def kt(s, size=30, color=WHITE):
    return Text(s, font=FONT, font_size=size, color=color)


def val_color(v):
    return interpolate_color(ManimColor(BASE), ManimColor(POS if v > 0 else NEG), min(1.0, abs(v) ** 0.75))


class SlidingWindow(Scene):
    def construct(self):
        self.camera.background_color = BG
        ids = [21, 87, 5, 140, 9, 33, 76, 2, 58, 64]
        cap = kt("긴 토큰 ID 줄 (예시 값)", 34).to_edge(UP)
        self.play(FadeIn(cap, shift=DOWN * 0.2))

        cells = VGroup(*[
            VGroup(Square(0.9, stroke_color=GREY_B, stroke_width=2, fill_color=BASE, fill_opacity=1), kt(str(n), 26))
            for n in ids
        ]).arrange(RIGHT, buff=0.12).shift(UP * 1.6)
        idx = VGroup(*[kt(str(i), 18, GREY_B).next_to(c, UP, 0.12) for i, c in enumerate(cells)])
        self.play(LaggedStart(*[FadeIn(c, shift=UP * 0.2) for c in cells], lag_ratio=0.08), run_time=1.6)
        self.play(FadeIn(idx), run_time=0.6)

        def window(start, new_cap):
            rect = SurroundingRectangle(cells[start:start + 4], color=POS, buff=0.08, stroke_width=4)
            inp = cells[start:start + 4].copy()
            tgt = cells[start + 1:start + 5].copy()
            for c in tgt:
                c[0].set_stroke(TEAL, 3)
            for c in inp:
                c[0].set_stroke(POS, 3)
            return rect, inp, tgt, new_cap

        # 창 1
        rect, inp, tgt, _ = window(0, None)
        self.play(Transform(cap, kt("창 크기 max_length = 4 만큼 잘라 input을 만든다", 32).to_edge(UP)), Create(rect))
        self.play(inp.animate.shift(DOWN * 1.8), run_time=1.2)
        in_lbl = kt("input", 24, POS).next_to(inp, LEFT, 0.4)
        self.play(FadeIn(in_lbl))
        self.play(Transform(cap, kt("한 칸 민 것이 target (정답)", 32).to_edge(UP)))
        self.play(tgt.animate.shift(DOWN * 3.6), run_time=1.2)
        tg_lbl = kt("target", 24, TEAL).next_to(tgt, DOWN, 0.3)
        self.play(FadeIn(tg_lbl))
        arrows = VGroup(*[
            Arrow(inp[j].get_bottom(), tgt[j].get_top(), buff=0.08, stroke_width=3, color=GREY_B,
                  max_tip_length_to_length_ratio=0.18)
            for j in range(4)
        ])
        self.play(Transform(cap, kt("input j칸까지 보고 → target j칸을 맞힌다 · 창 하나에 문제 4개", 30).to_edge(UP)),
                  LaggedStart(*[GrowArrow(a) for a in arrows], lag_ratio=0.25), run_time=1.6)
        self.wait(1.2)

        # 창 2 (stride 4)
        rect2, inp2, tgt2, _ = window(4, None)
        self.play(FadeOut(VGroup(inp, tgt, arrows, in_lbl, tg_lbl)),
                  Transform(cap, kt("stride = 4 만큼 창을 옮긴다", 32).to_edge(UP)))
        self.play(Transform(rect, rect2), run_time=1.2)
        self.play(inp2.animate.shift(DOWN * 1.8), tgt2.animate.shift(DOWN * 3.6), run_time=1.2)
        arrows2 = VGroup(*[
            Arrow(inp2[j].get_bottom(), tgt2[j].get_top(), buff=0.08, stroke_width=3, color=GREY_B,
                  max_tip_length_to_length_ratio=0.18)
            for j in range(4)
        ])
        self.play(LaggedStart(*[GrowArrow(a) for a in arrows2], lag_ratio=0.2), run_time=1.0)
        self.play(Transform(cap, kt("9번 토큰은 다음 창을 만들 길이가 남지 않아 쓰이지 않는다", 30).to_edge(UP)),
                  cells[9].animate.set_opacity(0.25), idx[9].animate.set_opacity(0.25))
        self.wait(1.5)
        self.play(FadeOut(Group(*self.mobjects)), run_time=0.8)


class TensorStory(ThreeDScene):
    def construct(self):
        self.camera.background_color = BG
        Bn, Tn, Dn = 4, 32, 64
        s, gap = 0.11, 0.7
        W, H = Dn * s, Tn * s
        vals = np.random.default_rng(7).uniform(-1, 1, (Bn, Tn, Dn))
        sb, st = 1, 9

        self.cap = None

        def caption(text):
            new = kt(text, 30).to_edge(UP)
            self.add_fixed_in_frame_mobjects(new)
            self.remove(new)
            anims = [FadeIn(new, shift=DOWN * 0.15)]
            if self.cap is not None:
                anims.append(FadeOut(self.cap))
            self.cap = new
            return anims

        def z_of(b):
            return -b * gap

        def row_center(t, b):
            return np.array([0, H / 2 - (t + 0.5) * s, z_of(b)])

        def slab(b, color):
            ghosts = VGroup(*[
                Rectangle(width=W, height=s * 0.86, stroke_width=0, fill_color=GRID, fill_opacity=0.9)
                .move_to(row_center(t, b)) for t in range(Tn)
            ])
            lines = VGroup(*[
                Line([-W / 2 + d * s, H / 2, z_of(b)], [-W / 2 + d * s, -H / 2, z_of(b)], stroke_width=0.5, color=BG)
                for d in range(1, Dn)
            ])
            border = Rectangle(width=W, height=H, stroke_color=color, stroke_width=2.5).move_to([0, 0, z_of(b)])
            return VGroup(ghosts, lines, border)

        # 1. 토큰 벡터 한 줄
        row = VGroup(*[
            Square(s, stroke_width=0.6, stroke_color=BG, fill_color=val_color(vals[sb, st, d]), fill_opacity=1)
            for d in range(Dn)
        ]).arrange(RIGHT, buff=0).move_to(ORIGIN).scale(1.5)
        self.play(*caption("토큰 하나 = 숫자 64개짜리 벡터 한 줄 (노랑 +, 파랑 −)"))
        self.play(LaggedStart(*[FadeIn(c, scale=0.6) for c in row], lag_ratio=0.03), run_time=1.8)
        br = Brace(row, DOWN, color=GREY_B)
        br_t = kt("D = 64칸 (emb_dim)", 26, GREY_B).next_to(br, DOWN, 0.15)
        self.play(GrowFromCenter(br), FadeIn(br_t))
        self.wait(1)

        # 2. 창 한 장 [T, D]
        win = slab(sb, PURPLE)
        self.play(FadeOut(br), FadeOut(br_t), *caption("자리 32개를 쌓으면 창 한 장 [T, D] = [32, 64]"))
        self.play(row.animate.scale(1 / 1.5).move_to(row_center(st, sb)), run_time=1.2)
        self.play(LaggedStart(*[FadeIn(g, shift=(g.get_center() - row.get_center()) * 0.3) for g in win[0]],
                              lag_ratio=0.03), FadeIn(win[1]), Create(win[2]), run_time=2)
        self.bring_to_front(row)
        br2 = Brace(win[2], LEFT, color=GREY_B)
        br2_t = kt("T = 32자리", 26, GREY_B).next_to(br2, LEFT, 0.15)
        self.play(GrowFromCenter(br2), FadeIn(br2_t))
        self.wait(1)

        # 3. batch 상자 [B, T, D]
        self.play(FadeOut(br2), FadeOut(br2_t))
        self.move_camera(phi=62 * DEGREES, theta=-58 * DEGREES, zoom=0.8, run_time=2.5)
        others = {b: slab(b, GREY_B) for b in range(Bn) if b != sb}
        self.play(*caption("창 4장을 겹치면 batch [B, T, D] = [4, 32, 64] · 숫자 8,192개"))
        self.play(LaggedStart(*[FadeIn(v, shift=IN * 1.2) for v in others.values()], lag_ratio=0.3), run_time=2.2)
        self.bring_to_front(row)
        self.wait(1)

        # 4. 위치 표 broadcasting
        pos = slab(0, TEAL).shift(OUT * 1.8)
        pos[0].set_fill(TEAL, opacity=0.25)
        self.play(*caption("위치 표 [T, D]는 한 장뿐 (B 축 없음)"))
        self.play(FadeIn(pos, shift=OUT * 0.5), run_time=1.2)
        self.play(*caption("broadcasting: 같은 위치 표가 창 4장 모두에 더해진다"))
        copies = [pos[2].copy() for _ in range(Bn)]
        self.play(LaggedStart(*[c.animate.move_to([0, 0, z_of(b)]) for b, c in enumerate(copies)], lag_ratio=0.25),
                  run_time=2.2)
        self.play(*[c.animate.set_stroke(opacity=0) for c in copies], FadeOut(pos), run_time=0.8)
        self.wait(0.5)

        # 5. 한 줄 = 64차원 공간의 점
        dim = []
        for sl in [win, *others.values()]:
            # set_opacity는 테두리 Rectangle의 흰 fill까지 켜서 하얗게 덮이므로 fill/stroke를 따로 낮춘다
            dim += [sl[0].animate.set_fill(opacity=0.25), sl[1].animate.set_stroke(opacity=0.1),
                    sl[2].animate.set_stroke(opacity=0.35)]
        self.play(*caption("상자에서 꺼낸 한 줄 = 64차원 공간의 점 하나"), *dim)
        target = np.array([3.2, 2.4, 1.2])
        self.play(row.animate.shift(OUT * 1.2), run_time=0.8)
        dot = Dot3D(target, radius=0.11, color=POS)
        self.play(row.animate.scale(0.02).move_to(target), run_time=1.4)
        self.play(FadeIn(dot), FadeOut(row), run_time=0.6)
        rng = np.random.default_rng(3)
        cloud = VGroup(*[
            Dot(target + rng.normal(0, 0.55, 3), radius=0.03, color=interpolate_color(ManimColor(NEG), ManimColor(POS), rng.uniform()))
            for _ in range(127)
        ])
        self.play(*caption("상자 하나 = 이런 점 128개 (창 4 × 자리 32)"),
                  LaggedStart(*[FadeIn(d, scale=0.3) for d in cloud], lag_ratio=0.01), run_time=2)
        self.begin_ambient_camera_rotation(rate=0.12)
        self.wait(4)
        self.stop_ambient_camera_rotation()
