"""Reproduce the paper's decoding-probability / overhead metrics.

The script evaluates the released checkpoints on one of the paper topologies
(Fig. 5) under a uniform packet-erasure channel, and prints:

  * the decoding-probability CDF ``P(N_s <= n)`` (Fig. 7 / Fig. 8 axes),
  * the mean number of source transmissions ``N_s`` and the decode success rate,
  * the decoding redundancy overhead ``(N_r - K) / K * 100`` (Table II),
  * per-episode source-transmission counts for further analysis.

The paper trained separate models per topology (N = 6 and N = 15). This script
uses the released checkpoints as-is, so only the N = 6 setting matches the
checkpoint's training topology; other topologies are zero-shot runs.

Examples:
    python reproduce_paper_fig7.py --topology n6 --per 0.05 --tests 500
    python reproduce_paper_fig7.py --topology n15 --per 0.05 --tests 200 --mode off
    python reproduce_paper_fig7.py --topology n6 --per 0.05 --tests 500 --rank real
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def build_parser():
    """Create the CLI parser."""
    parser = argparse.ArgumentParser(description="Reproduce AttenNC paper metrics")
    parser.add_argument("--topology", default="n6", help="n5 | n6 | n15 | n20 (paper Fig. 5)")
    parser.add_argument("--per", type=float, default=0.05, help="packet error rate of every link")
    parser.add_argument("--tests", type=int, default=500, help="number of evaluation episodes")
    parser.add_argument("--mode", choices=["on", "off"], default="on", help="relay coding-node selection")
    parser.add_argument(
        "--rank",
        choices=["gf", "real"],
        default="gf",
        help="gf = finite-field rank (repository default), real = legacy np.linalg.matrix_rank",
    )
    parser.add_argument("--max-sends", type=int, default=None, help="override Max_s_f")
    parser.add_argument("--csv", default=None, help="optional path for per-episode N_s values")
    return parser


def main(argv=None):
    """Run the evaluation and print paper-comparable metrics."""
    args = build_parser().parse_args(argv)

    # Topology / channel / rank selection must happen before the config modules load.
    os.environ["ATTNC_TOPOLOGY"] = args.topology
    os.environ["ATTNC_PER"] = str(args.per)
    sys.path.insert(0, str(BASE_DIR))

    import numpy as np
    import torch

    import config

    config.Max_test = args.tests
    config.device = torch.device("cpu")
    if args.max_sends is not None:
        config.Max_s_f = args.max_sends

    from config_parser import load_config
    from evaluate import run_evaluate
    import test as test_mod

    if args.rank == "real":
        import coding_buffers
        import forwarding
        import link_events
        import simulation_slots

        def _real_rank(matrix, field_size=None):
            array = np.asarray(matrix, dtype=float)
            return int(np.linalg.matrix_rank(array)) if array.size else 0

        coding_buffers.finite_field_rank = _real_rank
        link_events.finite_field_rank = _real_rank
        forwarding.finite_field_rank = _real_rank
        simulation_slots.generation_rank = lambda node, gid, field_size=None: _real_rank(
            coding_buffers.get_generation_buffer(node, gid)
        )

    cfg = load_config()
    cfg["enable_relay_coding_selection"] = args.mode == "on"
    K = cfg["K"]

    model, agent_s, agent_r = test_mod.build_agents(cfg, skip_compile=True)
    model_dir = BASE_DIR / "models" / "examples" / "best_by_avg_source_send" / f"selection_{args.mode}"
    test_mod.safe_load_network(agent_r, str(model_dir / "dqn_agent_r_min.pt"))
    test_mod.safe_load_network(agent_s, str(model_dir / "dqn_agent_s_min.pt"))
    if args.mode == "on":
        test_mod.safe_load_network(model, str(model_dir / "gnn_model_dqn.pt"))
    else:
        model = None

    best_state = model_dir / "best_epoch.pkl"
    out_dir = BASE_DIR / "results" / f"paper_{args.topology}_per{args.per}_{args.rank}_{args.mode}"
    start = time.time()
    metrics = run_evaluate(
        e=0,
        config=cfg,
        agent_s=agent_s,
        agent_r=agent_r,
        model=model,
        result_dir=str(out_dir),
        min_f=cfg["Max_s_f"],
        load_best_state=best_state.exists(),
        best_state_path=best_state,
        save_csv=False,
        show_test_progress=False,
    )

    counts = np.asarray(metrics["source_send_count_list"], dtype=int)
    max_sends = cfg["Max_s_f"]
    decoded = counts < max_sends

    print(
        f"topology={args.topology} nodes={cfg['node_num']} K={K} PER={args.per} "
        f"rank={args.rank} mode={args.mode} tests={args.tests} elapsed={time.time()-start:.1f}s"
    )
    print(
        f"Ns: mean={counts.mean():.3f} median={int(np.median(counts))} "
        f"min={counts.min()} max={counts.max()} decode_rate={decoded.mean():.3f}"
    )
    print(f"decoding redundancy overhead: {metrics['avg_overhead']:.2f}%  (Table II)")
    print("decoding probability P(Ns <= n):")
    for n in range(1, 21):
        bar = "#" * int(round((counts <= n).mean() * 40))
        print(f"  n={n:2d}: {(counts <= n).mean():.3f} {bar}")

    if args.csv:
        np.savetxt(args.csv, counts, fmt="%d", header="source_send_count", comments="")
        print(f"per-episode Ns written to {args.csv}")

    return metrics


if __name__ == "__main__":
    main()
