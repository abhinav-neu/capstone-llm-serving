"""Pull the presentation numbers for a load-test window out of CloudWatch.

Reads the stack's outputs to find the ALBs and ECS services, then writes two files:
  reports/metrics-<start>.md       summary tables (latency, throughput, limiter, errors, capacity)
  reports/metrics-<start>.csv      the same metrics per minute, for charts

Usage (times are UTC, or relative like -45m / -2h):
  python3 scripts/fetch_metrics.py --start -60m
  python3 scripts/fetch_metrics.py --start 2026-12-15T18:00 --end 2026-12-15T18:30

CloudWatch takes a minute or two to publish the last data points, so wait a moment after
the load test ends before running this.
"""
import argparse
import csv
import datetime as dt
import os
import re
import sys

import boto3

STACK = "LlmServingStack"
NAMESPACE = "INFO7375/LLM"
GW = [{"Name": "Service", "Value": "gateway"}]

# (section, label, namespace, metric, stat, dimensions-key, unit shown)
SPEC = [
    ("Latency", "Time to first token p50", NAMESPACE, "TTFTms", "p50", "gw", "ms"),
    ("Latency", "Time to first token p90", NAMESPACE, "TTFTms", "p90", "gw", "ms"),
    ("Latency", "Time to first token p99", NAMESPACE, "TTFTms", "p99", "gw", "ms"),
    ("Latency", "Full answer time p50", NAMESPACE, "TotalMs", "p50", "gw", "ms"),
    ("Latency", "Full answer time p90", NAMESPACE, "TotalMs", "p90", "gw", "ms"),
    ("Latency", "Full answer time p99", NAMESPACE, "TotalMs", "p99", "gw", "ms"),
    ("Latency", "Public ALB response time p50", "AWS/ApplicationELB", "TargetResponseTime", "p50", "public_alb", "s"),
    ("Latency", "Public ALB response time p99", "AWS/ApplicationELB", "TargetResponseTime", "p99", "public_alb", "s"),
    ("Throughput", "Answers finished", NAMESPACE, "TotalMs", "SampleCount", "gw", ""),
    ("Throughput", "Output tokens generated", NAMESPACE, "OutputTokens", "Sum", "gw", "tokens"),
    ("Throughput", "Tokens/s per answer p50", NAMESPACE, "OutputTokensPerSecond", "p50", "gw", "tok/s"),
    ("Throughput", "Tokens/s per answer p10 (slowest)", NAMESPACE, "OutputTokensPerSecond", "p10", "gw", "tok/s"),
    ("Throughput", "Public ALB requests", "AWS/ApplicationELB", "RequestCount", "Sum", "public_alb", ""),
    ("Rate limiter", "Rejected: out of tokens (429)", NAMESPACE, "RateLimited", "Sum", "gw", ""),
    ("Rate limiter", "Rejected: answer already streaming (409)", NAMESPACE, "ConcurrentRejected", "Sum", "gw", ""),
    ("Rate limiter", "Tokens charged up front", NAMESPACE, "TokensCharged", "Sum", "gw", "tokens"),
    ("Rate limiter", "Tokens refunded after the answer", NAMESPACE, "TokensRefunded", "Sum", "gw", "tokens"),
    ("Rate limiter", "Actual / estimated tokens p50", NAMESPACE, "TokenEstimateRatio", "p50", "gw", ""),
    ("Rate limiter", "Actual / estimated tokens p90", NAMESPACE, "TokenEstimateRatio", "p90", "gw", ""),
    ("Errors", "Gateway 2xx", "AWS/ApplicationELB", "HTTPCode_Target_2XX_Count", "Sum", "public_alb", ""),
    ("Errors", "Gateway 4xx", "AWS/ApplicationELB", "HTTPCode_Target_4XX_Count", "Sum", "public_alb", ""),
    ("Errors", "Gateway 5xx", "AWS/ApplicationELB", "HTTPCode_Target_5XX_Count", "Sum", "public_alb", ""),
    ("Errors", "ALB 502", "AWS/ApplicationELB", "HTTPCode_ELB_502_Count", "Sum", "public_alb", ""),
    ("Errors", "ALB 504 (timeout)", "AWS/ApplicationELB", "HTTPCode_ELB_504_Count", "Sum", "public_alb", ""),
    ("Errors", "Upstream (model) errors", NAMESPACE, "UpstreamErrors", "Sum", "gw", ""),
    ("Errors", "Safety blocks", NAMESPACE, "SafetyBlocks", "Sum", "gw", ""),
    ("Capacity", "Inference slots busy, max", NAMESPACE, "SlotsBusy", "Maximum", "gw", "slots"),
    ("Capacity", "Inference slots busy, average", NAMESPACE, "SlotsBusy", "Average", "gw", "slots"),
    ("Capacity", "Requests queued for a slot, max", NAMESPACE, "RequestsQueued", "Maximum", "gw", ""),
    ("Capacity", "Inference CPU, max", "AWS/ECS", "CPUUtilization", "Maximum", "inference_svc", "%"),
    ("Capacity", "Inference CPU, average", "AWS/ECS", "CPUUtilization", "Average", "inference_svc", "%"),
    ("Capacity", "Inference memory, max", "AWS/ECS", "MemoryUtilization", "Maximum", "inference_svc", "%"),
    ("Capacity", "Gateway CPU, max", "AWS/ECS", "CPUUtilization", "Maximum", "gateway_svc", "%"),
]


def parse_time(value, now):
    m = re.fullmatch(r"-(\d+)([mh])", value)
    if m:
        n = int(m.group(1))
        return now - (dt.timedelta(minutes=n) if m.group(2) == "m" else dt.timedelta(hours=n))
    t = dt.datetime.fromisoformat(value)
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def stack_dimensions(region):
    cfn = boto3.client("cloudformation", region_name=region)
    outputs = {o["OutputKey"]: o["OutputValue"] for o in cfn.describe_stacks(StackName=STACK)["Stacks"][0]["Outputs"]}
    elb = boto3.client("elbv2", region_name=region)
    public = next(
        lb for lb in elb.describe_load_balancers()["LoadBalancers"] if lb["DNSName"] == outputs["PublicAlbDns"]
    )
    alb_name = public["LoadBalancerArn"].split(":loadbalancer/")[1]  # app/<name>/<id>
    cluster = outputs["ClusterName"]
    return {
        "gw": GW,
        "public_alb": [{"Name": "LoadBalancer", "Value": alb_name}],
        "inference_svc": [{"Name": "ClusterName", "Value": cluster}, {"Name": "ServiceName", "Value": outputs["InferenceServiceName"]}],
        "gateway_svc": [{"Name": "ClusterName", "Value": cluster}, {"Name": "ServiceName", "Value": outputs["GatewayServiceName"]}],
    }


def fetch(cw, dims, start, end, period):
    """Returns {index: [(timestamp, value), ...]} for every SPEC row."""
    queries = [
        {
            "Id": "m{}".format(i),
            "MetricStat": {
                "Metric": {"Namespace": ns, "MetricName": metric, "Dimensions": dims[key]},
                "Period": period,
                "Stat": stat,
            },
            "ReturnData": True,
        }
        for i, (_, _, ns, metric, stat, key, _) in enumerate(SPEC)
    ]
    out = {i: [] for i in range(len(SPEC))}
    for chunk in range(0, len(queries), 100):
        token = None
        while True:
            kwargs = dict(MetricDataQueries=queries[chunk:chunk + 100], StartTime=start, EndTime=end, ScanBy="TimestampAscending")
            if token:
                kwargs["NextToken"] = token
            resp = cw.get_metric_data(**kwargs)
            for r in resp["MetricDataResults"]:
                out[int(r["Id"][1:])].extend(zip(r["Timestamps"], r["Values"]))
            token = resp.get("NextToken")
            if not token:
                break
    return out


def fmt(value, unit):
    if value is None:
        return "no data"
    if unit == "s":
        return "{:,.0f} ms".format(value * 1000)
    if unit in ("ms",):
        return "{:,.0f} ms".format(value)
    if unit in ("tok/s",):
        return "{:.1f} tok/s".format(value)
    if unit == "%":
        return "{:.1f}%".format(value)
    if unit == "slots":
        return "{:.1f}".format(value)
    if abs(value - round(value)) < 1e-9:
        return "{:,.0f}{}".format(value, " " + unit if unit else "")
    return "{:,.2f}{}".format(value, " " + unit if unit else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", default="-60m", help="UTC ISO time or -45m / -2h (default -60m)")
    ap.add_argument("--end", default=None, help="UTC ISO time (default now)")
    ap.add_argument("--region", default=os.environ.get("AWS_REGION", "us-east-1"))
    ap.add_argument("--out", default="reports")
    args = ap.parse_args()

    now = dt.datetime.now(dt.timezone.utc).replace(second=0, microsecond=0)
    start = parse_time(args.start, now).replace(second=0, microsecond=0)
    end = parse_time(args.end, now) if args.end else now + dt.timedelta(minutes=1)
    if end <= start:
        sys.exit("--end must be after --start")
    whole = int((end - start).total_seconds()) // 60 * 60

    cw = boto3.client("cloudwatch", region_name=args.region)
    dims = stack_dimensions(args.region)
    summary = fetch(cw, dims, start, start + dt.timedelta(seconds=whole), whole)
    series = fetch(cw, dims, start, end, 60)

    os.makedirs(args.out, exist_ok=True)
    stem = os.path.join(args.out, "metrics-" + start.strftime("%Y%m%dT%H%MZ"))

    lines = [
        "# Load-test metrics",
        "",
        "Window: {} to {} UTC ({} min). Source: CloudWatch, stack `{}`.".format(
            start.strftime("%Y-%m-%d %H:%M"), (start + dt.timedelta(seconds=whole)).strftime("%H:%M"), whole // 60, STACK
        ),
        "",
    ]
    section = None
    for i, (sec, label, _, _, _, _, unit) in enumerate(SPEC):
        if sec != section:
            lines += ["", "## " + sec, "", "| Metric | Value |", "|---|---|"]
            section = sec
        value = summary[i][0][1] if summary[i] else None
        lines.append("| {} | {} |".format(label, fmt(value, unit)))
    charged = summary[15][0][1] if summary[15] else 0
    refunded = summary[16][0][1] if summary[16] else 0
    finished = summary[8][0][1] if summary[8] else 0
    if charged:
        lines += ["", "Net tokens taken from buckets: {:,.0f} ({:.0%} of the up-front charge came back).".format(
            charged - refunded, refunded / charged)]
    if finished and whole:
        lines += ["Completed answers per minute: {:.2f}.".format(finished / (whole / 60))]
    with open(stem + ".md", "w") as f:
        f.write("\n".join(lines) + "\n")

    minutes = sorted({t for rows in series.values() for t, _ in rows})
    by_metric = {i: dict(rows) for i, rows in series.items()}
    with open(stem + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["minute_utc"] + ["{} ({})".format(s[1], s[6]) if s[6] else s[1] for s in SPEC])
        for t in minutes:
            w.writerow([t.strftime("%Y-%m-%d %H:%M")] + [
                "" if by_metric[i].get(t) is None else round(by_metric[i][t], 3) for i in range(len(SPEC))
            ])

    print("\n".join(lines))
    print("\nWrote {}.md and {}.csv".format(stem, stem))


if __name__ == "__main__":
    main()
