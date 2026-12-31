
"""Foundation model integration for synthetic research cases."""

import json
import math
import subprocess

MODEL_ID = "amazon.nova-micro-v1:0"

ALLOWED_FIELDS = {
    "default_probability",
    "delayed_months",
    "utilization"
}

ALLOWED_OBSERVATIONS = {
    "payment_delays_present",
    "no_payment_delays",
    "high_utilization",
    "moderate_utilization",
    "low_utilization"
}


def sanitize_input(case):
    """Forward only approved numerical fields."""
    clean = {}

    for field in ALLOWED_FIELDS:
        value = case.get(field)

        if type(value) not in (int, float):
            raise ValueError("Invalid input")

        if not math.isfinite(value):
            raise ValueError("Non-finite input")

        clean[field] = value

    if not 0 <= clean["default_probability"] <= 1:
        raise ValueError("Invalid probability")

    if not 0 <= clean["delayed_months"] <= 6:
        raise ValueError("Invalid delayed months")

    if clean["utilization"] < 0:
        raise ValueError("Invalid utilization")

    return clean


def validate_output(text, case):
    """Reject unexpected fields and unsupported observations."""
    result = json.loads(text)

    if not isinstance(result, dict):
        raise ValueError("Invalid response")

    if set(result) != {"observations", "status"}:
        raise ValueError("Unexpected output fields")

    if result["status"] != "research_only":
        raise ValueError("Invalid response status")

    observations = result["observations"]

    if not isinstance(observations, list):
        raise ValueError("Invalid observations")

    if len(observations) != 2:
        raise ValueError("Unexpected observation count")

    if not all(
        isinstance(item, str) and item in ALLOWED_OBSERVATIONS
        for item in observations
    ):
        raise ValueError("Unsafe observation")

    delay = (
        "payment_delays_present"
        if case["delayed_months"] > 0
        else "no_payment_delays"
    )

    utilization = case["utilization"]

    if utilization >= 0.8:
        usage = "high_utilization"
    elif utilization >= 0.3:
        usage = "moderate_utilization"
    else:
        usage = "low_utilization"

    if set(observations) != {delay, usage}:
        raise ValueError("Unsupported observations")

    return result


def invoke_bedrock(prompt):
    """Invoke the managed API using temporary AWS credentials."""
    messages = [{
        "role": "user",
        "content": [{"text": prompt}]
    }]

    command = [
        "aws", "bedrock-runtime", "converse",
        "--model-id", MODEL_ID,
        "--messages", json.dumps(messages),
        "--inference-config",
        json.dumps({"maxTokens": 256, "temperature": 0}),
        "--profile", "findoc-dev",
        "--region", "us-east-1",
        "--no-cli-pager",
        "--output", "json"
    ]

    response = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=True,
        timeout=30
    )

    payload = json.loads(response.stdout)

    return payload["output"]["message"]["content"][0]["text"]


def generate_summary(case, invoke=invoke_bedrock):
    try:
        clean = sanitize_input(case)
    except (ValueError, TypeError, AttributeError, OverflowError):
        return {
            "status": "invalid_input",
            "observations": []
        }

    prompt = (
        "Summarize this synthetic research record. "
        "Do not make lending decisions or recommendations. "
        "Return only JSON with status research_only and "
        "exactly two observations. "
        "For delayed_months greater than zero use "
        "payment_delays_present, otherwise no_payment_delays. "
        "For utilization >= 0.8 use high_utilization; "
        "for utilization >= 0.3 and below 0.8 use "
        "moderate_utilization; otherwise low_utilization. "
        "Use no other fields or text. Record: "
        + json.dumps(clean)
    )

    try:
        text = invoke(prompt)
    except Exception:
        return {
            "status": "service_unavailable",
            "observations": []
        }

    try:
        return validate_output(text, clean)
    except (ValueError, TypeError, KeyError):
        return {
            "status": "output_rejected",
            "observations": []
        }


if __name__ == "__main__":
    import sys
    from pathlib import Path

    case = json.loads(
        Path(sys.argv[1]).read_text(encoding="utf-8")
    )

    print(json.dumps(generate_summary(case), indent=2))
