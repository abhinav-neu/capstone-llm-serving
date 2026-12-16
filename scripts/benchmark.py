import asyncio
import httpx
import time
import statistics

URL = "http://localhost:8000/v1/chat"

CONCURRENCY_LEVELS = [1, 4, 8, 16, 32, 64]


async def send_request(client, request_id):
    payload = {
        "user_id": f"user-{request_id}",
        "messages": [
            {
                "role": "user",
                "content": "Write a detailed essay about distributed systems."
            }
        ],
        "max_tokens": 200,
        "stream": False
    }

    start = time.perf_counter()

    try:
        response = await client.post(URL, json=payload)
        elapsed = (time.perf_counter() - start) * 1000

        if response.status_code != 200:
            return {"status": response.status_code}

        data = response.json()

        return {
            "status": 200,
            "latency": elapsed,
            "ttft": data["ttft_ms"],
            "tokens": data["output_tokens"],
            "tps": data["tokens_per_second"]
        }

    except httpx.TimeoutException:
        return {"status": "timeout"}

    except Exception as error:
        return {"status": str(error)}


async def benchmark(concurrency):
    async with httpx.AsyncClient(timeout=90) as client:
        start = time.perf_counter()

        results = await asyncio.gather(*[
            send_request(client, i)
            for i in range(concurrency)
        ])

        duration = time.perf_counter() - start

    success = [r for r in results if r["status"] == 200]

    print(f"\nConcurrency: {concurrency}")
    print(f"Successful: {len(success)}/{concurrency}")
    print(f"Duration: {duration:.2f}s")

    if success:
        latencies = sorted(r["latency"] for r in success)
        ttfts = [r["ttft"] for r in success]
        total_tokens = sum(r["tokens"] for r in success)

        print(f"P50 latency: {statistics.median(latencies):.2f} ms")
        print(f"P95 latency: {latencies[int(0.95 * (len(latencies)-1))]:.2f} ms")
        print(f"Median TTFT: {statistics.median(ttfts):.2f} ms")
        print(f"Aggregate throughput: {total_tokens/duration:.2f} tok/s")
        print(f"Requests/sec: {len(success)/duration:.2f}")

    from collections import Counter
    print(f"Status codes: {dict(Counter(r['status'] for r in results))}")


async def main():
    for concurrency in CONCURRENCY_LEVELS:
        await benchmark(concurrency)
        await asyncio.sleep(3)


asyncio.run(main())