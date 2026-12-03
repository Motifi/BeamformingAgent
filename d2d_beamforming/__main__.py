"""Verify mobile D2D simulation panels and score or re-solve the registered WMMSE baseline."""
import argparse

from .evaluation import evaluate, write_scores
from .simulation import panel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    score = commands.add_parser("score", help="Score all registered beams with NumPy (default)")
    score.add_argument("--write-results", action="store_true", help="Refresh results/wmmse from raw channels and W")
    audit = commands.add_parser("audit", help="Verify raw trajectories in all registered simulation panels")
    audit.add_argument("--write-results", action="store_true", help="Write results/simulation/audit.json")
    commands.add_parser("sync-audit", help="Verify complete four-snapshot and one-snapshot CSI inputs on train/dev")
    solve = commands.add_parser("solve", help="Re-solve WMMSE on CPU using the fixed causal posterior")
    holdout = panel("holdout")
    solve.add_argument("--map", type=int, choices=sorted({m for m, _, _ in holdout.entries}))
    solve.add_argument("--frame", type=int, choices=range(holdout.first_frame, holdout.last_frame + 1),
                       metavar=f"{holdout.first_frame}..{holdout.last_frame}")
    args = parser.parse_args()
    if args.command == "sync-audit":
        from .sync_csi import PROTOCOL, audit_observations
        counts = audit_observations()
        print(f"{PROTOCOL['id']}  train={counts['train']:,}  dev={counts['dev']:,}  K=4/1")
        return
    if args.command == "audit":
        from .audit import run_audit
        run_audit(args.write_results)
        return
    if args.command == "solve":
        from .wmmse import reproduce
        reproduce(args.map, args.frame)
        return
    summary, routes, frames = evaluate()
    if getattr(args, "write_results", False):
        write_scores(summary, routes, frames)
    print(f"WMMSE  {summary['mean_wsr_bit_s_hz']:.10f} bit/s/Hz  "
          f"({summary['maps']} maps, {summary['scored_frames']:,} frames)")


if __name__ == "__main__":
    main()
