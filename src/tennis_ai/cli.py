"""Command line entry point: `tennis-ai <command> ...`."""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from pathlib import Path

from . import sound
from .config import AnalysisConfig
from .pipeline import Shot, analyze_pose


def _width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _width(text))


def print_shots(shots: list[Shot]) -> None:
    if not shots:
        print("沒有偵測到擊球。")
        return
    columns = [("#", 4), ("時間", 9), ("球種", 14), ("信心", 7), ("揮拍速度", 10), ("評分", 7)]
    header = "".join(_pad(name, w) for name, w in columns) + "建議"
    print(header)
    print("-" * _width(header))
    for s in shots:
        score = s.rating.score if s.rating else None
        tips = "；".join(s.rating.tips) if s.rating else ""
        print(
            f"{_pad(str(s.index + 1), 4)}"
            f"{_pad(f'{s.time_s:6.2f}s', 9)}"
            f"{_pad(s.label('zh'), 14)}"
            f"{_pad(f'{s.confidence:.0%}', 7)}"
            f"{_pad(f'{s.features.peak_speed:.1f}', 10)}"
            f"{_pad('-' if score is None else f'{score:.0f}', 7)}"
            f"{tips}"
        )
    print(
        "\n揮拍速度單位：每秒幾個軀幹長度（跟拍攝距離無關）。評分目前只依揮拍速度，球速與落點要等球追蹤完成。"
    )


def _config_from_args(args: argparse.Namespace) -> AnalysisConfig:
    return AnalysisConfig(
        handedness=args.hand,
        camera_view=args.view,
    )


def _print_orientation(seq, cfg: AnalysisConfig) -> None:
    from .swing import detect_orientation

    print(
        detect_orientation(seq, cfg).describe() + "（正反拍顛倒的話，改用 --hand / --view 指定）\n"
    )


def _write_json(path: str | None, shots: list[Shot] | list[tuple[int, Shot]], meta: dict) -> None:
    """shots: one player's, or (player number, shot) of several."""
    if not path:
        return
    rows = [
        s.to_dict() if isinstance(s, Shot) else {**s[1].to_dict(), "player": s[0]} for s in shots
    ]
    data = {**meta, "shots": rows}
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"結果已存到 {path}")


def _maybe_evaluate(labels: str | None, shots: list[Shot]) -> None:
    if not labels:
        return
    from .evaluation import evaluate, load_labels

    print()
    print(evaluate(shots, load_labels(labels)).summary())


# ------------------------------------------------------------------ commands
def cmd_demo(args: argparse.Namespace) -> None:
    from .evaluation import TruthShot, evaluate
    from .synthetic import DEMO_RALLY, make_rally, rules_config

    seq, times = make_rally(
        DEMO_RALLY,
        handedness=args.hand,
        camera_view=args.view,
        fps=args.fps,
        noise_px=args.noise,
        seed=args.seed,
    )
    print(
        f"合成資料：{len(DEMO_RALLY)} 拍，{seq.duration_s:.1f} 秒，"
        f"{args.fps:g} fps，骨架雜訊 {args.noise:g} px\n"
    )
    if args.save_pose:
        seq.save(args.save_pose)
    # Analyse as a real video would be: hand given, camera position detected.
    cfg = rules_config(handedness=args.hand, camera_view="auto")
    shots = analyze_pose(seq, cfg)
    print_shots(shots)
    truth = [TruthShot(t, *spec.truth) for t, spec in zip(times, DEMO_RALLY, strict=True)]
    print()
    print(evaluate(shots, truth).summary())
    _write_json(args.json, shots, {"source": "synthetic"})


def cmd_analyze(args: argparse.Namespace) -> None:
    from .pipeline import analyze_people
    from .video import extract_people, write_annotated_video

    cfg = _config_from_args(args)
    print(f"擷取骨架中：{args.video}", file=sys.stderr)
    people = extract_people(args.video, model=args.model, max_frames=args.max_frames)
    if not people:
        raise SystemExit("影片裡找不到人。")
    several = len(people) > 1
    if several:
        print(f"場上 {len(people)} 人，每個人分開分析（球員1 是最常出現、看起來最大的人）。\n")
    if args.save_pose:
        for k, seq in enumerate(people):
            path = Path(args.save_pose)
            path = path.with_name(f"{path.stem}-p{k + 1}{path.suffix}") if k else path
            seq.save(path)
            print(f"骨架資料已存到 {path}（之後可用 analyze-pose 快速重跑）")
    samples = sound.load_sound(args.video)
    impacts = sound.impacts(samples) if samples is not None else None
    results = analyze_people(people, cfg, impacts)
    kept = [r.shots for r in results]
    if results[0].ball is not None:
        check = results[0].ball
        if check["used"]:
            print(f"球：看到球被打出去 {check['hits']} 次，擊球數從球算")
            if check.get("back"):
                times = "、".join(f"{t:.1f}s" for t in check["back"])
                print(
                    f"對面：{len(check['back'])} 拍（{times}），對面的人太小或沒拍到，"
                    "從球被打回來推算（只有拍數）"
                )
        elif check["hits"] and check["with_swing"] < cfg.ball_min_with_swing:
            print("球：看到的球大多不是球員打出去的（可能是旁邊球場的球），只用動作判斷")
        else:
            print(
                f"球：只看到球被打出去 {check['hits']} 次（動作找到 {check['swings']} 次揮拍），"
                "影片裡看不清楚球，只用動作判斷"
            )
        print()
    for k, (seq, result, shots) in enumerate(zip(people, results, kept, strict=True)):
        if several:
            print(f"=== 球員{k + 1} ===")
        _print_orientation(seq, cfg)
        if result.sound is not None:
            check = result.sound
            print(
                f"擊球聲：確認 {check['confirmed']} 次揮拍，略過 {check['dropped']} 次"
                if check["used"]
                else "擊球聲：和揮拍對不上，只用動作判斷"
            )
        print_shots(shots)
        print()
    _maybe_evaluate(args.labels, kept[0])  # the labels are the main player's
    _write_json(
        args.json,
        [(k + 1, s) for k, shots in enumerate(kept) for s in shots],
        {"source": str(args.video), "fps": people[0].fps, "players": len(people)},
    )
    if args.out_video:
        write_annotated_video(args.video, args.out_video, people, kept)
        print(f"標註影片已存到 {args.out_video}")


def cmd_analyze_pose(args: argparse.Namespace) -> None:
    from .pose import PoseSequence

    seq = PoseSequence.load(args.pose)
    cfg = _config_from_args(args)
    _print_orientation(seq, cfg)
    shots = analyze_pose(seq, cfg)
    print_shots(shots)
    _maybe_evaluate(args.labels, shots)
    _write_json(args.json, shots, {"source": str(args.pose), "fps": seq.fps})


def cmd_speed(args: argparse.Namespace) -> None:
    from .ball_speed import DEFAULT_CONTACT_HEIGHT, estimate_shot_speed, estimate_speed

    height = args.height if args.height is not None else DEFAULT_CONTACT_HEIGHT[args.stroke]
    if args.distance is not None:
        est = estimate_speed(args.distance, args.time, height, args.spin, args.fps)
    elif args.hit and args.bounce:
        est = estimate_shot_speed(
            tuple(args.hit),
            tuple(args.bounce),
            hit_time_s=0.0,
            bounce_time_s=args.time,
            stroke=args.stroke,
            spin=args.spin,
            contact_height_m=height,
            fps=args.fps,
        )
    else:
        raise SystemExit("請給 --distance，或同時給 --hit 和 --bounce")
    print(
        f"飛行距離 {est.distance_m:.2f} m，飛行時間 {est.flight_time_s:.3f} s，"
        f"擊球高度 {height:.2f} m"
    )
    print(f"出手球速   {est.launch_kmh:6.1f} km/h（仰角 {est.launch_angle_deg:+.1f}°）")
    if est.low_kmh and est.high_kmh:
        print(f"  ±1 幀誤差範圍：{est.low_kmh:.1f} ~ {est.high_kmh:.1f} km/h")
    print(f"落地前球速 {est.bounce_kmh:6.1f} km/h")
    print(f"平均水平速度 {est.average_kmh:6.1f} km/h")


def cmd_score(args: argparse.Namespace) -> None:
    from .scoring import Match, MatchFormat

    fmt = MatchFormat(
        sets_to_win=(args.best_of + 1) // 2,
        no_ad=args.no_ad,
        final_set=args.final_set,
    )
    match = Match(fmt, first_server=0 if args.server.upper() == "A" else 1)
    for ch in args.points.upper():
        if ch not in "AB":
            continue
        if match.winner is not None:
            print("比賽已結束，剩下的分數忽略。")
            break
        match.point_won_by(0 if ch == "A" else 1)
        if args.verbose:
            print(f"{ch} 得分 → {match.score_text()}")
    if not args.verbose:
        print(match.score_text())


def cmd_ui(args: argparse.Namespace) -> None:
    from .web.server import serve

    serve(
        port=args.port, lan=args.lan, open_browser=not args.no_browser, save_runs=not args.no_save
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tennis-ai", description="網球擊球分析原型")
    sub = p.add_subparsers(dest="command", required=True)

    def add_player_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--hand",
            choices=["right", "left", "auto"],
            default="right",
            help="持拍手；auto = 揮得最快的那隻手",
        )
        sp.add_argument(
            "--view",
            choices=["auto", "behind", "front"],
            default="auto",
            help="auto: 自動判斷（預設）；behind: 相機在球員身後；front: 相機面對球員",
        )

    sp = sub.add_parser("demo", help="用合成資料跑一次完整流程")
    sp.add_argument("--hand", choices=["right", "left"], default="right", help="模擬球員的慣用手")
    sp.add_argument("--view", choices=["behind", "front"], default="behind", help="模擬的相機位置")
    sp.add_argument("--fps", type=float, default=30.0)
    sp.add_argument("--noise", type=float, default=1.5, help="骨架位置雜訊 (px)")
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--save-pose", help="把合成骨架存成 .npz")
    sp.add_argument("--json", help="結果輸出成 JSON")
    sp.set_defaults(func=cmd_demo)

    sp = sub.add_parser("ui", help="開啟網頁介面：上傳影片、看分析結果、修正標註、計分")
    sp.add_argument("--port", type=int, default=8000)
    sp.add_argument(
        "--lan", action="store_true", help="讓同一個 Wi-Fi 的手機也能打開（預設只有這台電腦）"
    )
    sp.add_argument("--no-browser", action="store_true", help="不要自動開瀏覽器")
    sp.add_argument("--no-save", action="store_true", help="不要保存分析過的骨架資料")
    sp.set_defaults(func=cmd_ui)

    sp = sub.add_parser("analyze", help="分析一支影片（需要 vision 套件）")
    sp.add_argument("video")
    add_player_args(sp)
    sp.add_argument("--model", choices=["lite", "full", "heavy"], default="full")
    sp.add_argument("--max-frames", type=int)
    sp.add_argument("--save-pose", help="把骨架存成 .npz，之後可用 analyze-pose 重跑")
    sp.add_argument("--json", help="結果輸出成 JSON")
    sp.add_argument("--out-video", help="輸出畫上骨架和球種的影片 (.mp4)")
    sp.add_argument("--labels", help="標註 CSV，用來算準確率")
    sp.set_defaults(func=cmd_analyze)

    sp = sub.add_parser("analyze-pose", help="分析之前存好的骨架 .npz（調參數時很快）")
    sp.add_argument("pose")
    add_player_args(sp)
    sp.add_argument("--json")
    sp.add_argument("--labels", help="標註 CSV，用來算準確率")
    sp.set_defaults(func=cmd_analyze_pose)

    sp = sub.add_parser("speed", help="由擊球點、落地點和飛行時間算球速")
    sp.add_argument("--time", type=float, required=True, help="擊球到落地的時間 (s)")
    sp.add_argument("--distance", type=float, help="擊球點到落地點的水平距離 (m)")
    sp.add_argument("--hit", type=float, nargs=2, metavar=("X", "Y"), help="擊球點球場座標 (m)")
    sp.add_argument("--bounce", type=float, nargs=2, metavar=("X", "Y"), help="落地點球場座標 (m)")
    sp.add_argument(
        "--stroke", default="groundstroke", choices=["groundstroke", "volley", "serve", "overhead"]
    )
    sp.add_argument("--spin", choices=["topspin", "flat", "slice", "lob"])
    sp.add_argument("--height", type=float, help="擊球高度 (m)，預設依擊球種類")
    sp.add_argument("--fps", type=float, help="影片 fps，用來估算 ±1 幀的誤差範圍")
    sp.set_defaults(func=cmd_speed)

    sp = sub.add_parser("score", help="依得分順序計分，例如 AABBA...")
    sp.add_argument("points", help="每個字元代表一分的得分者：A 或 B")
    sp.add_argument("--best-of", type=int, choices=[1, 3, 5], default=3)
    sp.add_argument("--no-ad", action="store_true", help="Deuce 時一球決勝")
    sp.add_argument(
        "--final-set", choices=["tiebreak", "match_tiebreak", "advantage"], default="tiebreak"
    )
    sp.add_argument("--server", default="A", choices=["A", "B", "a", "b"])
    sp.add_argument("-v", "--verbose", action="store_true", help="每一分都印出比分")
    sp.set_defaults(func=cmd_score)
    return p


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
