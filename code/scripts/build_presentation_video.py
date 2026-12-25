"""Build the merged, audio-balanced, 15-20 minute CO5115 Topic 8 presentation video."""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

BASE = Path(r"c:\Users\ASUS\Documents\Master\Algorithm\Assignment")
OUT_VIDEO = BASE / "Final_Submission" / "CO5115_Topic8_Presentation.mp4"
TEMP_DIR = BASE / "Final_Submission" / "report" / "_video_build"
TEMP_DIR.mkdir(parents=True, exist_ok=True)

FONT_BOLD = r"C:\Windows\Fonts\segoeuib.ttf"
FONT_REG = r"C:\Windows\Fonts\segoeui.ttf"

SPEED = 1.38  # 26m 06s / 1.38 = 18m 55s + 18.5s title cards = ~19m 13s
W, H = 1920, 1080
FPS = 30

SEGMENTS = [
    {
        "id": "part1_bastar",
        "src": BASE / "BA star" / "BA star present.webm",
        "card_title": "Part 1: Online BA* and BCD-BFS Baseline",
        "card_sub": "Boustrophedon Sweeping, A* Backtracking, and Complexity Analysis",
        "presenter": "Presenter: Đặng Minh Quân  (Student ID: 2670358)",
        "card_dur": 3.5,
        "pre_gain_db": 0.0,
    },
    {
        "id": "part2_cstar",
        "src": BASE / "C star" / "C star_Present.mp4",
        "card_title": "Part 2: C* Using Rapidly Covering Graphs",
        "card_sub": "Progressive RCG Construction, Hole TSP, Optimality Gap, and Four-Way Comparison",
        "presenter": "Presenter: Đặng Kiến Tường  (Student ID: 2670391)",
        "card_dur": 3.5,
        "pre_gain_db": 0.0,
    },
    {
        "id": "part3_eps_rl",
        "src": BASE / "repsilon_rll" / "RLandEpsilonStar present.mp4",
        "card_title": "Part 3: Simplified ε* and Grid Reinforcement Learning",
        "card_sub": "BFS Serpentine Adaptation, Multi-Scale SGCNN, Masked PPO, and Adversarial Tests",
        "presenter": "Presenter: Nguyễn Minh Bảo Ân  (Student ID: 2670248)",
        "card_dur": 3.5,
        "pre_gain_db": 14.0,  # Source is mean -41.8 dB / max -27.8 dB; pre-boost before 2-pass loudnorm
    },
]


def draw_centered_card(
    out_path: Path,
    kicker: str,
    title: str,
    subtitle: str,
    footer_lines: list[str],
    accent_rgb: tuple[int, int, int] = (56, 139, 253),
) -> None:
    img = Image.new("RGB", (W, H), (16, 24, 40))
    draw = ImageDraw.Draw(img)

    # Subtle accent bar on left and bottom rule
    draw.rectangle([0, 0, 18, H], fill=accent_rgb)
    draw.rectangle([120, H - 140, W - 120, H - 137], fill=(60, 75, 100))

    f_kicker = ImageFont.truetype(FONT_BOLD, 30)
    f_title = ImageFont.truetype(FONT_BOLD, 64)
    f_sub = ImageFont.truetype(FONT_REG, 36)
    f_foot = ImageFont.truetype(FONT_REG, 32)

    draw.text((140, 210), kicker, font=f_kicker, fill=(148, 197, 255))

    # Wrap title if needed
    words = title.split()
    lines, cur = [], ""
    for wd in words:
        cand = (cur + " " + wd).strip()
        if draw.textlength(cand, font=f_title) > W - 280 and cur:
            lines.append(cur)
            cur = wd
        else:
            cur = cand
    if cur:
        lines.append(cur)

    y = 295
    for ln in lines:
        draw.text((140, y), ln, font=f_title, fill=(248, 250, 252))
        y += 84

    # Accent underline below title
    draw.rectangle([140, y + 18, 420, y + 24], fill=accent_rgb)

    y += 58
    draw.text((140, y), subtitle, font=f_sub, fill=(203, 213, 225))

    fy = 690
    for fl in footer_lines:
        draw.text((140, fy), fl, font=f_foot, fill=(226, 232, 240))
        fy += 52

    draw.text((140, H - 108), "CO5115 Advanced Algorithms  |  Topic 8: Online Complete Coverage Path Planning", font=ImageFont.truetype(FONT_REG, 24), fill=(148, 163, 184))
    img.save(out_path, "PNG")


def run_cmd(cmd: list[str], desc: str) -> subprocess.CompletedProcess:
    print(f"[ffmpeg] {desc} ...")
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        print(p.stderr[-2000:])
        raise RuntimeError(f"Command failed ({desc}): rc={p.returncode}")
    return p


def card_to_clip(img_path: Path, dur: float, out_mp4: Path) -> None:
    run_cmd([
        "ffmpeg", "-y",
        "-loop", "1", "-i", str(img_path),
        "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
        "-t", f"{dur:.3f}",
        "-vf", f"scale={W}:{H},setsar=1,fps={FPS},format=yuv420p,fade=t=in:st=0:d=0.4,fade=t=out:st={dur-0.4:.3f}:d=0.4",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-shortest",
        str(out_mp4),
    ], f"card clip {out_mp4.name}")


def measure_loudnorm(src: Path, pre_filter: str) -> dict[str, str]:
    af = f"{pre_filter},loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json" if pre_filter else "loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json"
    p = subprocess.run(
        ["ffmpeg", "-i", str(src), "-vn", "-sn", "-dn", "-af", af, "-f", "null", "NUL"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    m = re.search(r"\{\s*\"input_i\".*?\}", p.stderr, re.DOTALL)
    if not m:
        raise RuntimeError(f"Could not parse loudnorm JSON for {src.name}:\n{p.stderr[-1200:]}")
    import json
    return json.loads(m.group(0))


def transcode_segment(seg: dict, out_mp4: Path) -> None:
    src = seg["src"]
    gain = seg["pre_gain_db"]
    pre_parts = []
    if gain > 0:
        pre_parts.append(f"volume={gain:.1f}dB")
    pre_parts.append(f"atempo={SPEED:.4f}")
    pre_filter = ",".join(pre_parts)

    # Pass 1: measure true integrated loudness of the pre-gained, sped-up audio
    stats = measure_loudnorm(src, pre_filter)
    print(f"  loudnorm pass1 {seg['id']}: input_i={stats['input_i']} LUFS, input_tp={stats['input_tp']} dBTP")

    af_final = (
        f"{pre_filter},"
        f"loudnorm=I=-16:TP=-1.5:LRA=11:"
        f"measured_I={stats['input_i']}:"
        f"measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:"
        f"measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:"
        f"linear=true,"
        f"aresample=48000"
    )
    vf_final = (
        f"setpts=PTS/{SPEED:.6f},"
        f"scale={W}:{H}:force_original_aspect_ratio=decrease,"
        f"pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:color=black,"
        f"setsar=1,fps={FPS},format=yuv420p"
    )

    run_cmd([
        "ffmpeg", "-y",
        "-i", str(src),
        "-vf", vf_final,
        "-af", af_final,
        "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
        "-fps_mode", "cfr",
        str(out_mp4),
    ], f"transcode {seg['id']}")


def main() -> None:
    cards_dir = TEMP_DIR / "cards"
    cards_dir.mkdir(parents=True, exist_ok=True)
    clips: list[Path] = []

    # Opening card
    open_png = cards_dir / "00_opening.png"
    draw_centered_card(
        open_png,
        kicker="ADVANCED ALGORITHMS (CO5115)  |  FINAL PROJECT PRESENTATION",
        title="Topic 8: Online Complete Coverage Path Planning in Unknown Environments",
        subtitle="Comparative Study of BA*, BCD-BFS, C*, Simplified ε*, and Grid Reinforcement Learning",
        footer_lines=[
            "Đặng Minh Quân (2670358): Online BA* and BCD-BFS Baseline",
            "Đặng Kiến Tường (2670391): C* (RCG), Integration, and Four-Way Comparison",
            "Nguyễn Minh Bảo Ân (2670248): Simplified ε* and Grid Reinforcement Learning",
        ],
        accent_rgb=(37, 99, 235),
    )
    open_mp4 = TEMP_DIR / "00_opening.mp4"
    card_to_clip(open_png, 4.0, open_mp4)
    clips.append(open_mp4)

    # Presenter cards + transcoded segments
    accents = [(31, 78, 121), (46, 125, 50), (217, 119, 6)]
    for i, seg in enumerate(SEGMENTS, start=1):
        c_png = cards_dir / f"{i:02d}_card_{seg['id']}.png"
        draw_centered_card(
            c_png,
            kicker=f"SECTION {i} OF 3",
            title=seg["card_title"],
            subtitle=seg["card_sub"],
            footer_lines=[seg["presenter"]],
            accent_rgb=accents[i - 1],
        )
        c_mp4 = TEMP_DIR / f"{i:02d}_card_{seg['id']}.mp4"
        card_to_clip(c_png, seg["card_dur"], c_mp4)
        clips.append(c_mp4)

        s_mp4 = TEMP_DIR / f"{i:02d}_seg_{seg['id']}.mp4"
        transcode_segment(seg, s_mp4)
        clips.append(s_mp4)

    # Closing summary card
    close_png = cards_dir / "99_closing.png"
    draw_centered_card(
        close_png,
        kicker="SUMMARY OF FOUR-WAY EVALUATION (25 SHARED MAPS)",
        title="Key Findings Across Online Coverage Paradigms",
        subtitle="100% deterministic coverage for BA*, C*, and simplified ε* versus capped incomplete pure RL",
        footer_lines=[
            "Shortest paths and lowest overlap: C* (658.7 length, 7.73% overlap at r = 5)",
            "Fastest runtime and fewest turns: Simplified ε* (0.054 ms/step, 168.8 turns)",
            "Balanced heuristic baseline: BA* (725.1 length, 16.40% overlap, 192.4 turns)",
            "Pure Grid RL (100k cap): 0/25 completions (72.6% at r = 2, 65.7% at r = 5)",
        ],
        accent_rgb=(16, 185, 129),
    )
    close_mp4 = TEMP_DIR / "99_closing.mp4"
    card_to_clip(close_png, 4.0, close_mp4)
    clips.append(close_mp4)

    # Concatenate via concat demuxer
    concat_txt = TEMP_DIR / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{p.as_posix()}'" for p in clips) + "\n", encoding="utf-8")

    run_cmd([
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-c", "copy",
        "-movflags", "+faststart",
        str(OUT_VIDEO),
    ], f"concat -> {OUT_VIDEO.name}")

    # Clean up intermediate MP4s (keep card PNGs in scratch? No, remove all temp video files cleanly)
    print(f"Final video written: {OUT_VIDEO} ({OUT_VIDEO.stat().st_size / (1024*1024):.1f} MB)")


if __name__ == "__main__":
    main()
