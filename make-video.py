#!/usr/bin/env python3
"""ReRead demo video (voiced, ~90s).
Storyboard: problem -> v1 run -> what traces showed -> v2 run -> result.
Narration: edge-tts en-US-AriaNeural. Cards rendered with PIL; if Sentry
screenshots exist in screenshots/, they are inserted as segments.
"""
import json
import os
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = "/tmp/reread-video"
os.makedirs(WORK, exist_ok=True)
EDGE = "/tmp/ttsvenv/bin/edge-tts"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
REG = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
MONO = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
W, H = 1280, 720
BG = (18, 16, 32)
FG = (240, 238, 250)
ACCENT = (255, 107, 107)
GREEN = (80, 220, 160)
MUTED = (170, 165, 200)


def card(path, title, lines, title_color=FG):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 10], fill=ACCENT)
    y = 90
    d.text((80, y), title, font=ImageFont.truetype(BOLD, 52),
           fill=title_color)
    y += 110
    for text, size, color, mono in lines:
        d.text((80, y), text,
               font=ImageFont.truetype(MONO if mono else REG, size),
               fill=color)
        y += size + 26
    img.save(path)
    return path


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-3000:])
        sys.exit(1)
    return r


SEGMENTS = [
    (card(f"{WORK}/c0.png", "ReRead", [
        ("An IoT fault-triage agent, traced with Sentry", 34, MUTED, False),
        ("My agent read the same manual 96 times.", 34, FG, False),
        ("And got dumber. Sentry counted.", 34, ACCENT, False),
    ]),
     "ReRead. An I o T fault triage agent, traced with Sentry. "
     "My agent read the same manual ninety-six times, and got dumber. "
     "Sentry counted."),
    (card(f"{WORK}/c1.png", "The agent", [
        ("12 device fault cases: power, drift, network,", 32, FG, False),
        ("motor, thermal, unknown sensor", 32, FG, False),
        ("Tools: parse_log, check_thresholds,", 30, MUTED, True),
        ("       lookup_manual, escalate, draft_report", 30, MUTED, True),
        ("Model: local Naive Bayes. No external LLM,", 32, FG, False),
        ("so every token is measurable and reproducible.", 32, FG, False),
    ]),
     "The agent triages twelve device fault cases with five tools and a "
     "small local model. No external L L M, so every token it consumes is "
     "measurable, and every number in this demo is reproducible offline."),
    (card(f"{WORK}/c2.png", "Version 1: the naive loop", [
        ("$ python agent.py --version v1", 30, GREEN, True),
        ("cases=12  correct=4  model_calls=96", 30, FG, True),
        ("input_tokens=56436  tool_errors=10", 30, ACCENT, True),
        ("", 20, FG, False),
        ("Reports looked perfectly formatted.", 32, FG, False),
        ("Eight of twelve faults were called 'motor'.", 32, ACCENT, False),
    ]),
     "Version one, the naive loop. Four of twelve cases triaged correctly. "
     "Ninety-six model calls, fifty-six thousand input tokens, ten tool "
     "errors. The reports looked perfectly formatted, but eight of twelve "
     "faults were called motor, whatever they really were."),
    (card(f"{WORK}/c3.png", "What the traces showed", [
        ("96 chat spans, ~588 tokens each,", 32, FG, False),
        ("to classify ONE log line.", 32, ACCENT, False),
        ("The whole 582-token manual, re-read per line,", 32, FG, False),
        ("outvoted the log it was supposed to explain.", 32, FG, False),
        ("Plus: duplicate lines paid for repeatedly,", 32, MUTED, False),
        ("and a doomed escalate tool retried 5 times.", 32, MUTED, False),
    ]),
     "Sentry's traces showed why. Ninety-six chat spans, about five "
     "hundred eighty-eight tokens each, to classify one log line. The "
     "agent re-read the entire manual for every line, and the manual "
     "outvoted the log. Duplicate lines were paid for repeatedly, and a "
     "doomed escalate tool was retried five times per case."),
    (card(f"{WORK}/c4.png", "Version 2: the fix", [
        ("Retrieve the section, not the manual", 34, GREEN, False),
        ("Deduplicate lines, one model call per case", 34, GREEN, False),
        ("One escalate attempt, then a fallback report", 34, GREEN, False),
        ("", 20, FG, False),
        ("$ python agent.py --version v2", 30, GREEN, True),
        ("cases=12  correct=12  model_calls=12", 30, FG, True),
        ("input_tokens=1620  tool_errors=2", 30, FG, True),
    ]),
     "Version two applies what the traces pointed to. Retrieve the one "
     "relevant manual section, deduplicate the log, one model call per "
     "case, and one escalate attempt with a fallback instead of a retry "
     "loop. Twelve of twelve correct. Sixteen hundred input tokens."),
    (card(f"{WORK}/c5.png", "Same model. Same tools.", [
        ("Only the loop changed.", 36, FG, False),
        ("35x fewer input tokens", 40, GREEN, False),
        ("4/12  ->  12/12 correct", 40, GREEN, False),
        ("97% of v1's tokens were manual text", 32, MUTED, False),
        ("the model never needed.", 32, MUTED, False),
        ("A report tells you what the agent concluded.", 30, FG, False),
        ("Only the trace tells you what it read.", 30, ACCENT, False),
    ]),
     "Same model, same tools, only the loop changed. Thirty-five times "
     "fewer input tokens, and every case correct. Ninety-seven percent of "
     "version one's tokens were manual text the model never needed. A "
     "report tells you what the agent concluded. Only the trace tells you "
     "what it actually read."),
]

# Insert Sentry screenshots if the browser captured any.
shots = sorted(
    os.path.join(HERE, "screenshots", f)
    for f in os.listdir(os.path.join(HERE, "screenshots"))
    if f.endswith((".png", ".jpg"))) if os.path.isdir(
        os.path.join(HERE, "screenshots")) else []
for i, shot in enumerate(shots[:2]):
    SEGMENTS.insert(4 + i, (shot,
                            "And here is the evidence in Sentry itself: "
                            "the agent spans, the token usage, and the "
                            "error spans, side by side for both versions."))

segs = []
for i, (img, speech) in enumerate(SEGMENTS):
    audio = f"{WORK}/seg{i}.mp3"
    run([EDGE, "--voice", "en-US-AriaNeural", "--rate=-4%",
         "--text", speech, "--write-media", audio])
    dur = float(json.loads(run(
        ["ffprobe", "-v", "quiet", "-print_format", "json",
         "-show_format", audio]).stdout)["format"]["duration"]) + 0.7
    out = f"{WORK}/seg{i}.mp4"
    run(["ffmpeg", "-y", "-loop", "1", "-i", img, "-i", audio,
         "-vf", "scale=1280:720:force_original_aspect_ratio=decrease,"
                "pad=1280:720:(ow-iw)/2:(oh-ih)/2,fps=30,format=yuv420p",
         "-t", f"{dur:.2f}", "-c:v", "libx264", "-preset", "medium",
         "-c:a", "aac", "-af", "apad", "-shortest", out])
    segs.append(out)
    print(i, round(dur, 1), "s")

with open(f"{WORK}/list.txt", "w") as f:
    for s in segs:
        f.write(f"file '{s}'\n")
final = os.path.join(HERE, "reread-demo.mp4")
run(["ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", f"{WORK}/list.txt",
     "-c", "copy", final])
info = json.loads(run(["ffprobe", "-v", "quiet", "-print_format", "json",
                       "-show_format", "-show_streams", final]).stdout)
print("FINAL", final, "duration", info["format"]["duration"],
      "streams", [(s["codec_type"], s["codec_name"])
                  for s in info["streams"]])
vol = run(["ffmpeg", "-i", final, "-af", "volumedetect",
           "-f", "null", "/dev/null"]).stderr
print([ln for ln in vol.splitlines() if "mean_volume" in ln
       or "max_volume" in ln])
