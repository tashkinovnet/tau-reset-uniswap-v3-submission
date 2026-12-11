"""Выгрузка снимков Ethereum из архивного узла."""

import argparse
import csv
import gzip
import io
import json
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from config import block_grid, data_dir

V3 = "0x8ad599c3a0ff1de082011efddc58f1908eb6e6d8"
V2 = "0xb4e16d0168e52d35cacd2c6185b44281ec28c9dc"
MULTICALL = "0xca11bde05977b3631167028862be2a173976ca11"
CALLS = [
    (MULTICALL, "0f28c97d"),
    (V3, "3850c7bd"),
    (V3, "1a686502"),
    (V3, "f3058399"),
    (V3, "46141319"),
    (V2, "0902f1ac"),
    (V2, "18160ddd"),
]
HEADER = "block unixtime sqrtPriceX96 tick protocol liquidity fg0 fg1 reserve0 reserve1 supply".split()


def word(value):
    return value.to_bytes(32, "big")


def calldata():
    # ABI for Multicall3.aggregate((address,bytes)[]).
    items = [
        word(int(addr, 16))
        + word(64)
        + word(4)
        + bytes.fromhex(selector).ljust(32, b"\0")
        for addr, selector in CALLS
    ]
    offsets = b"".join(
        word(32 * len(items) + sum(map(len, items[:i]))) for i in range(len(items))
    )
    return (
        "0x252dba42" + (word(32) + word(len(items)) + offsets + b"".join(items)).hex()
    )


def decode(value, block):
    raw = bytes.fromhex(value[2:])

    def uint(offset):
        return int.from_bytes(raw[offset : offset + 32], "big")

    assert uint(0) == block
    start = uint(32)
    assert uint(start) == len(CALLS)
    parts = []
    for i in range(len(CALLS)):
        pos = start + 32 + uint(start + 32 + i * 32)
        parts.append([uint(j) for j in range(pos + 32, pos + 32 + uint(pos), 32)])
    stamp, slot, liq, fg0, fg1, reserves, supply = parts
    tick = slot[1] if slot[1] < 2**255 else slot[1] - 2**256
    assert min(stamp[0], slot[0], liq[0], *reserves[:2], supply[0]) > 0
    return [
        block,
        stamp[0],
        slot[0],
        tick,
        slot[5],
        liq[0],
        fg0[0],
        fg1[0],
        *reserves[:2],
        supply[0],
    ]


def fetch_batch(blocks, endpoints):
    queries = [
        dict(
            id=b,
            jsonrpc="2.0",
            method="eth_call",
            params=[dict(to=MULTICALL, data=calldata()), hex(b)],
        )
        for b in blocks
    ]
    for attempt in range(10):
        try:
            request = Request(
                endpoints[attempt % len(endpoints)],
                data=json.dumps(queries).encode(),
                headers={
                    "Content-Type": "application/json",
                    "User-Agent": "course-research/1.0",
                },
            )
            with urlopen(request, timeout=30) as response:
                replies = {item["id"]: item for item in json.load(response)}
            return [decode(replies[b]["result"], b) for b in blocks]
        except (ValueError, KeyError, OSError, TypeError) as error:
            if attempt == 9:
                raise RuntimeError(f"archive call failed, blocks {blocks}") from error
            time.sleep(min(2**attempt, 8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rpc", action="append", help="archival Ethereum RPC; repeat for fallback"
    )
    parser.add_argument(
        "--cache", type=Path, help="directory for resumable batch files"
    )
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    out = data_dir(args.validation) / "ethereum.csv.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    endpoints = args.rpc or [
        "https://eth-mainnet.public.blastapi.io",
        "https://eth.drpc.org",
        "https://1rpc.io/eth",
    ]
    blocks = list(block_grid(args.validation))
    if args.probe:
        print(dict(zip(HEADER, fetch_batch(blocks[:1], endpoints)[0])))
        return
    batches = [blocks[i : i + 3] for i in range(0, len(blocks), 3)]

    def read_batch(batch):
        if args.cache is None:
            return fetch_batch(batch, endpoints)
        args.cache.mkdir(parents=True, exist_ok=True)
        path = args.cache / f"{batch[0]}-{batch[-1]}.json"
        if path.exists():
            return json.loads(path.read_text())
        rows = fetch_batch(batch, endpoints)
        path.write_text(json.dumps(rows))
        return rows

    with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as handle:
        tmp = Path(handle.name)
    with (
        ThreadPoolExecutor(6) as pool,
        tmp.open("wb") as target,
        gzip.GzipFile(filename="", mode="wb", fileobj=target, mtime=0) as compressed,
        io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream,
    ):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(HEADER)
        for i, rows in enumerate(pool.map(read_batch, batches)):
            writer.writerows(rows)
            if i % 40 == 0:
                print(f"{i + 1}/{len(batches)} batches", flush=True)
    tmp.replace(out)


if __name__ == "__main__":
    main()
