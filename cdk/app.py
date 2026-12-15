#!/usr/bin/env python3

import os
import aws_cdk as cdk

from stack import LlmServingStack

app = cdk.App()

compute_type = (
    app.node.try_get_context("compute_type") or "cpu"
).lower()

if compute_type not in ("cpu", "gpu"):
    raise ValueError(
        "compute_type must be either cpu or gpu"
    )

stack_id = (
    "LlmServingGpuStack"
    if compute_type == "gpu"
    else "LlmServingStack"
)

LlmServingStack(
    app,
    stack_id,
    compute_type=compute_type,
    env=cdk.Environment(
        account=os.environ.get("CDK_DEFAULT_ACCOUNT"),
        region=os.environ.get(
            "CDK_DEFAULT_REGION",
            "us-east-1"
        ),
    ),
)

app.synth()