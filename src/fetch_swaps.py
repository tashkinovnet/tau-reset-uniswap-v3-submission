"""Загружаем события Swap с исходными знаками сумм и состоянием пула."""

import argparse
import csv
import gzip
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

from config import block_grid, data_dir
from fetch import V3

TOPIC = "0xc42079f94a6350d7e6235f29174924f928cc2ac818eb64fed8004e115fbcca67"
RPC = [
    "https://ethereum.public.blockpi.network/v1/rpc/public",
    "https://rpc.flashbots.net",
]


def signed(word):
    return word - 2**256 if word >= 2**255 else word


def fetch(pair):
    start, end = pair
    query = dict(
        jsonrpc="2.0",
        id=1,
        method="eth_getLogs",
        params=[
            dict(address=V3, topics=[TOPIC], fromBlock=hex(start), toBlock=hex(end))
        ],
    )
    for n in range(10):
        try:
            request = Request(
                RPC[n % len(RPC)],
                data=json.dumps(query).encode(),
                headers={
                    "Content-Type": "application/json",
                    "User-Agent": "course-research/1.0",
                },
            )
            with urlopen(request, timeout=30) as response:
                events = json.load(response)["result"]
            rows = []
            for entry in events:
                assert not entry.get("removed") and entry["address"].lower() == V3
                assert entry["topics"][0] == TOPIC
                data = entry["data"][2:]
                assert len(data) == 320
                a0, a1, sqrtp, liquidity, tick = (
                    int(data[i : i + 64], 16) for i in range(0, 320, 64)
                )
                rows.append(
                    [
                        int(entry["blockNumber"], 16),
                        int(entry["logIndex"], 16),
                        signed(a0),
                        signed(a1),
                        sqrtp,
                        liquidity,
                        signed(tick),
                    ]
                )
            return sorted(rows)
        except (OSError, KeyError, ValueError):
            if n == 9:
                raise
            time.sleep(min(2**n, 8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation", action="store_true")
    args = parser.parse_args()
    grid = block_grid(args.validation)
    first, last = grid[0], grid[-1]
    out = data_dir(args.validation) / "swaps.csv.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    chunks = [(i, min(i + 1799, last)) for i in range(first + 1, last + 1, 1800)]
    tmp = out.with_suffix(".partial")
    with (
        ThreadPoolExecutor(4) as pool,
        tmp.open("wb") as target,
        gzip.GzipFile(filename="", mode="wb", fileobj=target, mtime=0) as compressed,
        io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream,
    ):
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "block",
                "log_index",
                "amount0",
                "amount1",
                "sqrtPriceX96",
                "liquidity",
                "tick",
            ]
        )
        for i, rows in enumerate(pool.map(fetch, chunks)):
            writer.writerows(rows)
            if i % 60 == 0:
                print(f"{i + 1}/{len(chunks)}", flush=True)
    tmp.replace(out)


if __name__ == "__main__":
    main()
