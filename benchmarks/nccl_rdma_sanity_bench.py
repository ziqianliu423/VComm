import argparse
import socket
import torch
import torch.distributed as dist


def main():
    parser = argparse.ArgumentParser(description="Cross-node NCCL over RDMA / Socket benchmark")
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--master-addr", type=str, required=True)
    parser.add_argument("--master-port", type=int, default=29500)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()

    torch.cuda.set_device(0)
    device = torch.device("cuda:0")

    print(
        f"[Rank {args.rank}] Host={socket.gethostname()} "
        f"GPU={torch.cuda.get_device_name(0)} "
        f"PyTorch={torch.__version__} NCCL={torch.cuda.nccl.version()}",
        flush=True,
    )

    dist.init_process_group(
        backend="nccl",
        init_method=f"tcp://{args.master_addr}:{args.master_port}",
        rank=args.rank,
        world_size=args.world_size,
        device_id=device,
    )

    # Correctness check
    t_check = torch.full((1024,), float(args.rank + 1), device=device, dtype=torch.float32)
    dist.all_reduce(t_check, op=dist.ReduceOp.SUM)
    torch.cuda.synchronize()
    expected = float(args.world_size * (args.world_size + 1) // 2)
    assert torch.all(t_check == expected), f"AllReduce check failed: got {t_check[0].item()}, expected {expected}"
    if args.rank == 0:
        print(f"[Rank 0] Correctness check PASSED (sum={t_check[0].item():.1f})", flush=True)

    sizes_bytes = [
        4 * 1024,
        64 * 1024,
        1 * 1024 * 1024,
        16 * 1024 * 1024,
        64 * 1024 * 1024,
        256 * 1024 * 1024,
        512 * 1024 * 1024,
        1024 * 1024 * 1024,
    ]

    if args.rank == 0:
        print("\n=== AllReduce Benchmark (world_size=2) ===", flush=True)
        print(f"{'Size':>12} | {'Time (ms)':>10} | {'AlgBW (GB/s)':>13} | {'BusBW (GB/s)':>13}", flush=True)
        print("-" * 58, flush=True)

    for nbytes in sizes_bytes:
        numel = nbytes // 4
        buf = torch.ones(numel, dtype=torch.float32, device=device)
        for _ in range(args.warmup):
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize()
        dist.barrier()

        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        for _ in range(args.iters):
            dist.all_reduce(buf, op=dist.ReduceOp.SUM)
        end_ev.record()
        torch.cuda.synchronize()

        elapsed_ms = start_ev.elapsed_time(end_ev) / args.iters
        algbw = (nbytes / 1e9) / (elapsed_ms / 1e3)
        busbw = algbw * (2 * (args.world_size - 1) / args.world_size)
        if args.rank == 0:
            label = (
                f"{nbytes // (1024*1024)} MB" if nbytes >= 1024 * 1024 else f"{nbytes // 1024} KB"
            )
            print(f"{label:>12} | {elapsed_ms:10.3f} | {algbw:13.3f} | {busbw:13.3f}", flush=True)
        del buf

    if args.rank == 0:
        print("\n=== Unidirectional Send/Recv (Rank 0 -> Rank 1) ===", flush=True)
        print(f"{'Size':>12} | {'Time (ms)':>10} | {'Bandwidth (GB/s)':>17} | {'Throughput (Gbps)':>18}", flush=True)
        print("-" * 66, flush=True)

    for nbytes in [1 * 1024 * 1024, 16 * 1024 * 1024, 64 * 1024 * 1024, 256 * 1024 * 1024, 512 * 1024 * 1024]:
        numel = nbytes // 4
        buf = torch.ones(numel, dtype=torch.float32, device=device)
        for _ in range(args.warmup):
            if args.rank == 0:
                dist.send(buf, dst=1)
            else:
                dist.recv(buf, src=0)
        torch.cuda.synchronize()
        dist.barrier()

        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        for _ in range(args.iters):
            if args.rank == 0:
                dist.send(buf, dst=1)
            else:
                dist.recv(buf, src=0)
        end_ev.record()
        torch.cuda.synchronize()
        dist.barrier()

        elapsed_ms = start_ev.elapsed_time(end_ev) / args.iters
        bw_gbs = (nbytes / 1e9) / (elapsed_ms / 1e3)
        bw_gbps = bw_gbs * 8.0
        if args.rank == 0:
            label = f"{nbytes // (1024*1024)} MB"
            print(f"{label:>12} | {elapsed_ms:10.3f} | {bw_gbs:17.3f} | {bw_gbps:18.2f}", flush=True)
        del buf

    if args.rank == 0:
        print("\n=== Bidirectional Send/Recv (Rank 0 <-> Rank 1) ===", flush=True)
        print(f"{'Size/dir':>12} | {'Time (ms)':>10} | {'Per-Dir (GB/s)':>15} | {'Total BiDir (GB/s)':>19}", flush=True)
        print("-" * 66, flush=True)

    peer = 1 - args.rank
    for nbytes in [16 * 1024 * 1024, 64 * 1024 * 1024, 256 * 1024 * 1024, 512 * 1024 * 1024]:
        numel = nbytes // 4
        send_buf = torch.ones(numel, dtype=torch.float32, device=device)
        recv_buf = torch.zeros(numel, dtype=torch.float32, device=device)
        for _ in range(args.warmup):
            ops = [
                dist.P2POp(dist.isend, send_buf, peer),
                dist.P2POp(dist.irecv, recv_buf, peer),
            ]
            reqs = dist.batch_isend_irecv(ops)
            for r in reqs:
                r.wait()
        torch.cuda.synchronize()
        dist.barrier()

        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        for _ in range(args.iters):
            ops = [
                dist.P2POp(dist.isend, send_buf, peer),
                dist.P2POp(dist.irecv, recv_buf, peer),
            ]
            reqs = dist.batch_isend_irecv(ops)
            for r in reqs:
                r.wait()
        end_ev.record()
        torch.cuda.synchronize()
        dist.barrier()

        elapsed_ms = start_ev.elapsed_time(end_ev) / args.iters
        per_dir = (nbytes / 1e9) / (elapsed_ms / 1e3)
        total_bw = per_dir * 2.0
        if args.rank == 0:
            label = f"{nbytes // (1024*1024)} MB"
            print(f"{label:>12} | {elapsed_ms:10.3f} | {per_dir:15.3f} | {total_bw:19.3f}", flush=True)
        del send_buf, recv_buf

    dist.destroy_process_group()
    if args.rank == 0:
        print("\n[Rank 0] Benchmark completed successfully.", flush=True)


if __name__ == "__main__":
    main()
