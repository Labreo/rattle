"""Draws the post's timing visuals from Sentry span times and the phone's own recording.
    uv run --with pillow python docs/post/visuals.py [cover|live|fifteen|faster|held]
Needs the local recordings in runs/ (git-ignored) and ffmpeg."""
import json, statistics as st, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

IMG = Path("docs/post/img"); SPANS = json.loads(Path("docs/post/spans-microwave-after.json").read_text())
BG, INK, MUT, GRID, LISTEN, THINK = "#f5f4ee", "#1b1f2e", "#565b70", "#dcdae6", "#c8502f", "#3b2f8f"
F = lambda n, b=0: ImageFont.truetype("/System/Library/Fonts/HelveticaNeue.ttc", n, index=b)
QS = [json.loads(l) for l in open("eval/results/v2after-microwave-2026-12-21.jsonl")]


def recording(path, t0, lo, hi):
    """Motion (strongest axis, mean removed) and sound level, in seconds after t0 on the Mac's clock."""
    acc, snd, lag = [], [], []
    for l in open(path):
        e = json.loads(l); m = e["msg"]; at = e["at_ms"] / 1000 - t0
        if m["type"] == "accel":
            acc += [(r[0] / 1000 - t0, *r[1:4]) for r in m["rows"]]
            if lo - 40 < at < hi + 40: lag.append(at - (m["rows"][-1][0] / 1000 - t0))
        elif m["type"] == "sound" and lo <= at <= hi: snd.append((at, m["level_dbfs"]))
    off = st.median(lag); acc = sorted((r[0] + off, *r[1:]) for r in acc); acc = [r for r in acc if lo <= r[0] <= hi]
    ax = max((1, 2, 3), key=lambda a: st.pvariance([r[a] for r in acc])); mu = st.fmean(r[ax] for r in acc)
    return [(r[0], r[ax] - mu) for r in acc], snd


def gif(frames, out, fps, hold=0, colors=128):
    with tempfile.TemporaryDirectory() as d:
        n = len(frames)
        with ThreadPoolExecutor() as p: list(p.map(lambda i: frames[i].save(f"{d}/{i:04d}.png"), range(n)))
        for k in range(hold): frames[-1].save(f"{d}/{n + k:04d}.png")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(fps), "-i", f"{d}/%04d.png", "-vf",
                        f"split[a][b];[a]palettegen=max_colors={colors}:stats_mode=full[p];[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle", str(out)], check=True)
    print(out, round(out.stat().st_size / 1e6, 2), "MB", n + hold, "frames")


def live():
    """The caught trace in real time: Sentry's spans over what the phone recorded in the same seconds."""
    T0, END, W, H, X0, X1 = 1797859826.872781, 18.29, 1200, 800, 190, 1160
    acc, snd = recording("runs/microwave-after.jsonl", T0, 0, END + .2)
    X = lambda t: X0 + t / END * (X1 - X0)
    rows = [("Model", [(0, .78), (.78, 2.11), (2.19, 3.52), (13.53, 18.29)], THINK), ("read_vibration", [(3.52, 8.52)], LISTEN), ("read_sound", [(8.52, 13.52)], LISTEN)]
    notes = [(0, "Asked: “How long are the on and off periods?”"), (2.11, "It answers without a sensor reading. Code sends it back and opens a Sentry issue."),
             (3.52, "It listens for vibration. The microwave is running."), (7.5, "The microwave stops and beeps, one second before this reading ends."),
             (8.52, "Now it listens for sound. The beep fades into silence."), (13.53, "The model writes one answer from both readings.")]
    va, vb, sa, sb = 420, 540, 600, 690
    YV = lambda v: (va + vb) / 2 - max(-.25, min(.25, v)) / .25 * (vb - va) / 2
    YS = lambda v: sb - (max(-55, min(-10, v)) + 55) / 45 * (sb - sa)

    def frame(t, done=False):
        im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
        d.text((40, 28), "The microwave stopped while my agent was answering", font=F(34, 1), fill=INK)
        d.text((40, 74), "Top: spans from the Sentry trace. Bottom: what the phone recorded in the same seconds.", font=F(20), fill=MUT)
        d.text((X1, 74), f"{min(t, END):4.1f} s", font=F(20, 1), fill=INK, anchor="ra")
        note = [n for a, n in notes if a <= t][-1]
        if done: note = "Answer: “The phone felt the machine running, and the sound level was -49.6 dBFS.”"
        d.rounded_rectangle((40, 112, X1, 168), 8, fill=THINK if done else "#e6e3f1"); d.text((60, 140), note, font=F(23, 1), fill="#ffffff" if done else INK, anchor="lm")
        for s in range(0, 19, 3):
            d.line((X(s), 190, X(s), 700), fill=GRID); d.text((X(s), 708), f"{s} s", font=F(17), fill=MUT, anchor="ma")
        for i, (name, sp, c) in enumerate(rows):
            y = 200 + i * 58; d.text((X0 - 14, y + 19), name, font=F(19, 1), fill=INK, anchor="rm")
            for a, b in sp:
                if t > a: d.rounded_rectangle((X(a) + 1, y, max(X(min(b, t)) - 1, X(a) + 3), y + 38), 4, fill=c)
        if t >= 8.52: d.text((X(8.52) + 12, 277), "vibration_detected: true", font=F(19, 1), fill=INK, anchor="lm")
        if t >= 13.52: d.text((X(13.52) + 12, 335), "level: -49.6 dBFS", font=F(19, 1), fill=INK, anchor="lm")
        if t >= 2.11: d.ellipse((X(2.15) - 8, 180, X(2.15) + 8, 196), fill="#e0a100", outline=BG, width=2); d.text((X(2.15) + 14, 188), "Sentry issue", font=F(17, 1), fill=INK, anchor="lm")
        d.text((X0 - 14, 470), "Vibration", font=F(19, 1), fill=INK, anchor="rm"); d.text((X0 - 14, 494), "m/s², ±0.25", font=F(16), fill=MUT, anchor="rm")
        d.text((X0 - 14, 635), "Sound level", font=F(19, 1), fill=INK, anchor="rm"); d.text((X0 - 14, 659), "-55 to -10 dBFS", font=F(16), fill=MUT, anchor="rm")
        p = [(X(a), YV(v)) for a, v in acc if a <= t]
        if len(p) > 1: d.line(p, fill=INK, width=2)
        q = [(X(a), YS(v)) for a, v in snd if a <= t]
        if len(q) > 1: d.line(q, fill=INK, width=3, joint="curve")
        if t >= 7.5:
            for y in range(390, 700, 12): d.line((X(7.5), y, X(7.5), y + 6), fill=LISTEN, width=2)
            d.text((X(7.5) + 10, 404), "microwave stops", font=F(18, 1), fill=INK, anchor="lm"); d.text((X(9.4), 586), "2,048 Hz beep", font=F(18, 1), fill=INK, anchor="mm")
        if not done: d.line((X(t), 190, X(t), 700), fill=INK, width=1)
        d.text((40, 758), "Shown in real time. The two readings never overlapped, so one saw it running and the other heard it after.", font=F(19), fill=MUT)
        return im
    fps = 10; fr = [frame(i / fps) for i in range(int(END * fps) + 1)] + [frame(END + .1, True)]
    gif([fr[-1]] * 1 + fr, IMG / "trace-meets-signal.gif", fps, hold=50, colors=64)


def fifteen():
    W, H, X0, X1, S = 1200, 900, 470, 1150, 2
    im = Image.new("RGB", (W * S, H * S), BG); d = ImageDraw.Draw(im); X = lambda t: (X0 + t / 22 * (X1 - X0)) * S
    L = sum(b - a for _, _, s in SPANS for n, a, b in s if n != "chat"); C = sum(b - a for _, _, s in SPANS for n, a, b in s if n == "chat"); T = sum(x[1] for x in SPANS)
    print("listen", round(L, 1), "model", round(C, 1), "total", round(T, 1), "share", round(L / T, 3), round(C / T, 3))
    both = [s for _, _, s in SPANS if {"read_vibration", "read_sound"} <= {n for n, *_ in s}]
    print("answers with both sensors", len(both), "serial listening", round(sum(b - a for s in both for n, a, b in s if n != "chat"), 1), "if together", round(sum(max(b - a for n, a, b in s if n != "chat") for s in both), 1))
    d.text((40 * S, 26 * S), "Every microwave answer after the fix, as Sentry timed it", font=F(32 * S, 1), fill=INK)
    d.text((40 * S, 70 * S), f"Of {T:.0f} seconds, the phone was listening for {L:.0f} and the model was working for {C:.0f}.", font=F(20 * S), fill=MUT)
    for x, c, n in ((40, LISTEN, "Listening to the machine"), (300, THINK, "Model working")):
        d.rounded_rectangle((x * S, 108 * S, (x + 18) * S, 126 * S), 3 * S, fill=c); d.text(((x + 26) * S, 117 * S), n, font=F(18 * S), fill=INK, anchor="lm")
    for s in range(0, 21, 5):
        d.line((X(s), 146 * S, X(s), 850 * S), fill=GRID, width=S); d.text((X(s), 858 * S), f"{s} s", font=F(16 * S), fill=MUT, anchor="ma")
    for i, ((tid, tot, sp), q) in enumerate(zip(SPANS, QS)):
        assert q["trace_id"].startswith(tid); y = 150 + i * 47
        d.text(((X0 - 16) * S, (y + 15) * S), q["question"], font=F(18 * S), fill=INK, anchor="rm")
        for n, a, b in sp: d.rounded_rectangle((X(a) + S, y * S, X(b) - S, (y + 30) * S), 3 * S, fill=THINK if n == "chat" else LISTEN)
        d.text((X(tot) + 8 * S, (y + 15) * S), f"{tot:.1f} s" + (", sent back" if tid == "aaa43ed8" else ""), font=F(16 * S), fill=INK, anchor="lm")
    im.save(IMG / "fifteen-answers.png", optimize=True)


def cover():
    """Real footage, the phone's real motion from the same run, and the answer the agent gave."""
    CLIP = "runs/clips-microwave/WhatsApp Video 2026-12-21 at 7.04.43 PM.mp4"; fps, n, W, H = 10, 60, 1000, 420
    tid = "b52b4a65fea343e3a3baef9d0876eae3"; q = [json.loads(l) for l in open("eval/results/v2before-microwave-2026-12-21.jsonl")][1]; assert q["trace_id"] == tid
    acc, _ = recording("runs/microwave-before.jsonl", 1797858553, -4, 12)
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["ffmpeg", "-v", "error", "-i", CLIP, "-t", str(n / fps), "-vf", f"fps={fps},eq=brightness=0.02:gamma=1.75:contrast=1.18:saturation=1.7,scale=742:420", f"{d}/%03d.png"], check=True)
        vid = [Image.open(p).convert("RGB").copy() for p in sorted(Path(d).glob("*.png"))]
    fade = Image.linear_gradient("L").rotate(90).resize((230, H)); mask = Image.new("L", (560, H), 0); mask.paste(255, (0, 0, 260, H)); mask.paste(fade.transpose(Image.FLIP_LEFT_RIGHT) if fade.getpixel((0, 0)) < fade.getpixel((229, 0)) else fade, (260, 0))

    def frame(i):
        im = Image.new("RGB", (W, H), "#0b0b10"); im.paste(vid[i % len(vid)].crop((130, 0, 690, H)), (0, 0), mask); d = ImageDraw.Draw(im); x = 500
        d.text((x, 42), "What my phone felt", font=F(21, 1), fill="#ff9b73")
        t = 2 + i / fps; p = [(x + (a - t + 5) / 5 * 460, 122 - max(-.4, min(.4, v)) / .4 * 46) for a, v in acc if t - 5 <= a <= t]
        d.line(p, fill="#ff8a5c", width=2)
        d.text((x, 196), "What my agent said", font=F(21, 1), fill="#b9acff")
        d.rounded_rectangle((x, 230, 960, 336), 12, fill="#3f319b"); d.text((x + 20, 247), "“I do not have information on\nwhether the microwave is running.”", font=F(25, 1), fill="#ffffff", spacing=9)
        d.text((x, 362), "Found, fixed and re-tested with Sentry traces", font=F(18), fill="#d6d3e6")
        return im
    fr = [frame(i) for i in range(min(n, len(vid)))]; gif(fr, IMG / "cover.gif", fps, colors=160)


def faster():
    """The treadmill speeds up from 3 to 6 km/h; the agent, holding the 3 km/h samples, says it has nothing to compare."""
    CLIP = "runs/clips/WhatsApp Video 2026-12-19 at 8.47.28 AM (1).mp4"; T0, A, B, fps, W, H = 1797649414.8, -78, 8, 8, 1000, 560
    q = [json.loads(l) for l in open("eval/results/v1-treadmill-2026-12-19.jsonl")][4]; assert q["id"] == "tm-05"
    raw = []
    for l in open("runs/treadmill-2026-12-19.jsonl"):
        e = json.loads(l); at = e["at_ms"] / 1000 - T0
        if e["msg"]["type"] == "accel" and A - 3 <= at <= B: raw += [(at, *r[1:4]) for r in e["msg"]["rows"]]
    rms = [(t, max(st.pstdev([r[k] for r in raw if t - 3 < r[0] <= t]) for k in (1, 2, 3))) for t in range(A, B + 1)]
    print("3 km/h", round(st.median(v for t, v in rms if t < -36), 3), "6 km/h", round(st.median(v for t, v in rms if t > -20), 3))
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["ffmpeg", "-v", "error", "-t", "5", "-i", CLIP, "-vf", f"fps={fps},crop=505:300:343:180,scale=455:270", f"{d}/%03d.png"], check=True)
        vid = [Image.open(p).convert("RGB").copy() for p in sorted(Path(d).glob("*.png"))]
    vid += vid[-2:0:-1]  # play forward then back, so the loop has no jump
    X0, X1, YA, YB = 560, 970, 130, 330
    X = lambda t: X0 + (t - A) / (B - A) * (X1 - X0); Y = lambda v: YB - v / .22 * (YB - YA)

    def frame(i, t, asked, said):
        im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
        d.text((30, 22), "I doubled the speed. The phone felt it. The agent missed it.", font=F(29, 1), fill=INK)
        im.paste(vid[i % len(vid)], (30, 78)); d.text((30, 354), "My treadmill at 6 km/h, filmed just after this answer", font=F(16), fill=MUT)
        d.text((X0 - 45, 78), "Vibration the phone felt (m/s², RMS)", font=F(18, 1), fill=INK)
        for v in (0, .1, .2): d.line((X0, Y(v), X1, Y(v)), fill=GRID); d.text((X0 - 8, Y(v)), f"{v:.1f}", font=F(15), fill=MUT, anchor="rm")
        p = [(X(a), Y(v)) for a, v in rms if a <= t]
        if len(p) > 1: d.line(p, fill=LISTEN, width=4, joint="curve")
        d.text((X(-57), Y(.075)), "3 km/h", font=F(20, 1), fill=INK, anchor="mm")
        if t > -22: d.text((X(-14), Y(.212)), "6 km/h", font=F(20, 1), fill=INK, anchor="mm")
        d.text((X0, 354), "86 seconds of the recording, sped up", font=F(16), fill=MUT)
        if asked:
            for y in range(YA, YB, 12): d.line((X(0), y, X(0), y + 6), fill=INK, width=2)
            d.text((X(0) - 8, YB - 14), "asked here", font=F(15, 1), fill=INK, anchor="rm")
            d.rounded_rectangle((30, 396, 420, 444), 10, fill="#e6e3f1"); d.text((48, 420), q["question"], font=F(21, 1), fill=INK, anchor="lm")
        if said:
            d.rounded_rectangle((30, 456, 970, 536), 10, fill=THINK)
            d.text((48, 468), "“I do not have previous readings to compare the current state and determine\nif the speed has changed.”", font=F(22, 1), fill="#ffffff", spacing=8)
        return im
    n = 44; fr = [frame(i, A + (B - A) * min(1, i / (n - 8)), i >= n - 8, False) for i in range(n)] + [frame(i, B, True, i >= n + 8) for i in range(n, n + 48)]
    gif(fr, IMG / "treadmill-faster.gif", fps, colors=96)


def held():
    """Two views of one Sentry model call: the prompt it was sent and the answer it gave."""
    a = Image.open("runs/sentry-shots/tm05-v1-input.jpg").convert("RGB"); b = Image.open("runs/sentry-shots/tm05-v1-output.jpg").convert("RGB")
    a = a.crop((757, 340, 1205, 802)); b = b.crop((757, 418, 1205, 880))
    im = Image.new("RGB", (448 * 2 + 60, 462 + 74), BG); d = ImageDraw.Draw(im)
    for x, p, t in ((20, a, "In its prompt: 301 samples from 3 km/h"), (488, b, "Its answer, from 9.3K input tokens")): im.paste(p, (x, 54)); d.text((x, 18), t, font=F(21, 1), fill=INK)
    im.save(IMG / "treadmill-held-the-reading.png", optimize=True)


for name in sys.argv[1:] or ["cover", "live", "fifteen", "faster", "held"]: globals()[name]()
