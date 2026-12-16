"""Index every existing chat into OpenSearch, or count what is indexed.

The OpenSearch domain sits in private subnets, so this script does not talk to it directly:
it invokes the search indexer Lambda (which runs inside the VPC) with {"action": "backfill"}.
The backfill is idempotent (document ids come from DynamoDB keys), so it is safe to re-run
after an outage or a mapping change.

Usage:
  python3 scripts/search_backfill.py            # backfill, then print the document count
  python3 scripts/search_backfill.py --count    # only the count
"""
import argparse
import json
import sys

import boto3

STACK = "LlmServingStack"


def indexer_name(region: str) -> str:
    cfn = boto3.client("cloudformation", region_name=region)
    outputs = cfn.describe_stacks(StackName=STACK)["Stacks"][0].get("Outputs", [])
    for o in outputs:
        if o["OutputKey"] == "SearchIndexerName":
            return o["OutputValue"]
    sys.exit("Stack output SearchIndexerName not found; is the search feature deployed?")


def invoke(fn: str, region: str, action: str) -> dict:
    lam = boto3.client("lambda", region_name=region)
    resp = lam.invoke(FunctionName=fn, Payload=json.dumps({"action": action}).encode())
    body = json.loads(resp["Payload"].read() or b"{}")
    if resp.get("FunctionError"):
        sys.exit("Indexer failed: {}".format(json.dumps(body)[:500]))
    return body


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", action="store_true", help="only print the indexed document count")
    parser.add_argument("--region", default="us-east-1")
    args = parser.parse_args()
    fn = indexer_name(args.region)
    if not args.count:
        print("backfill:", json.dumps(invoke(fn, args.region, "backfill")))
    print("count:", json.dumps(invoke(fn, args.region, "count")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
