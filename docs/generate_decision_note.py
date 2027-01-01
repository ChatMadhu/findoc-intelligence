import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from textwrap import fill

fig = plt.figure(figsize=(8.27, 11.69), facecolor="white")

fig.text(
    0.08, 0.95,
    "FinDoc Intelligence",
    fontsize=22, weight="bold", color="#0F172A"
)

fig.text(
    0.08, 0.92,
    "Technical Decision Note",
    fontsize=14, color="#475569"
)

fig.add_artist(plt.Line2D(
    [0.08, 0.92], [0.90, 0.90],
    transform=fig.transFigure,
    color="#1D4ED8", linewidth=2
))

sections = [
    (
        "1. Objective",
        "Deploy a credit default probability research model through "
        "a controlled release pipeline and demonstrate safe integration "
        "with a managed foundation model using synthetic records."
    ),
    (
        "2. Cloud architecture",
        "GitHub Actions was selected for cloud evaluation and deployment "
        "because dedicated SageMaker resources were unavailable within "
        "the account quotas. Amazon S3 stores processed data, model "
        "artifacts, release candidates and approval evidence. MLflow "
        "provides local model versioning."
    ),
    (
        "3. Evaluation and release control",
        "The calibrated XGBoost model is evaluated against recall, ROC AUC, "
        "average precision, calibration and robustness criteria. "
        "A controlled failure test demonstrates registration rejection. "
        "The ROC AUC threshold of 0.75 is a retrospective prototype "
        "criterion. Manual approval and SHA-256 verification are "
        "required before deployment."
    ),
    (
        "4. Model serving",
        "Container-based AWS Lambda deployment was selected because "
        "the inference dependencies exceeded the Lambda ZIP size limit. "
        "Amazon ECR stores the container image. Deployment by image "
        "digest and numbered Lambda versions supports traceability "
        "and rollback verification."
    ),
    (
        "5. Security and foundation model safety",
        "GitHub OIDC and temporary IAM credentials avoid permanent "
        "access keys in the workflow. The foundation model receives "
        "only allowlisted numerical attributes. Strict JSON validation "
        "and factual observation checks reject unsupported outputs. "
        "Dependency failures return an empty, controlled response."
    ),
    (
        "6. Verification and limitations",
        "The final deployment verified cloud approval, model checksum, "
        "container digest and authenticated inference on Lambda version 2. "
        "All 36 automated tests passed. Live Bedrock invocation remained "
        "unavailable; successful response handling was mock-tested. "
        "The S3 registry, single approver and fixed release identifier "
        "are prototype limitations. The two Lambda versions contain "
        "the same trained model."
    ),
    (
        "7. Rollback and cost management",
        "Rollback would restore a previously approved deployment after "
        "verifying its image digest and model checksum, followed by "
        "authenticated inference. No live rollback was performed. "
        "On-demand services reduce idle compute requirements. "
        "Unused resources should be removed when no longer required."
    )
]

y = 0.87

for heading, body in sections:
    fig.text(
        0.08, y, heading,
        fontsize=11.5, weight="bold", color="#1D4ED8",
        va="top"
    )
    y -= 0.026

    wrapped = fill(body, width=98)

    fig.text(
        0.08, y, wrapped,
        fontsize=9.5, color="#334155",
        va="top", linespacing=1.45
    )

    y -= (wrapped.count("\n") + 1) * 0.017
    y -= 0.019

assert y > 0.035, "Content exceeds page layout"

fig.savefig("docs/technical_decision_note.pdf")
plt.close(fig)

print("Technical decision note generated.")
