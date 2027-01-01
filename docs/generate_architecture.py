import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(16, 10))

fig.patch.set_facecolor("#F8FAFC")
ax.set_xlim(0, 16)
ax.set_ylim(0, 10)
ax.axis("off")

def box(x, y, w, h, title, subtitle, color):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor="white",
        edgecolor=color,
        linewidth=1.8
    )
    ax.add_patch(patch)

    ax.text(
        x+w/2, y+h*0.67, title,
        ha="center", va="center",
        fontsize=11, fontweight="bold",
        color=color
    )

    ax.text(
        x+w/2, y+h*0.29, subtitle,
        ha="center", va="center",
        fontsize=8.5, color="#475569"
    )

def arrow(x1, y1, x2, y2, label=None):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>",
            color="#64748B",
            lw=1.5
        )
    )

    if label:
        ax.text(
            (x1+x2)/2+0.12,
            (y1+y2)/2,
            label,
            fontsize=8,
            color="#475569"
        )

blue = "#1D4ED8"
green = "#15803D"
orange = "#B45309"
purple = "#7C3AED"
red = "#B91C1C"

ax.text(
    8, 9.65,
    "FinDoc Intelligence",
    ha="center",
    fontsize=25,
    fontweight="bold",
    color="#0F172A"
)


ax.text(
    5.2, 8.75,
    "MACHINE LEARNING PIPELINE",
    ha="center",
    fontsize=13,
    fontweight="bold",
    color=blue
)

ax.text(
    13, 8.75,
    "FOUNDATION MODEL COMPONENT",
    ha="center",
    fontsize=13,
    fontweight="bold",
    color=purple
)

box(
    0.5, 7.5, 4.1, 0.9,
    "Local Model Development",
    "UCI dataset | Features | XGBoost | MLflow",
    blue
)

box(
    5.8, 7.5, 4.1, 0.9,
    "Amazon S3",
    "Processed data and model artifacts",
    green
)

arrow(4.6, 7.95, 5.8, 7.95)

box(
    5.8, 6.1, 4.1, 0.9,
    "GitHub Actions: Evaluation",
    "Quality criteria and robustness checks",
    blue
)

arrow(7.85, 7.5, 7.85, 7.0)

box(
    0.5, 6.1, 4.1, 0.9,
    "Failed Quality Gate",
    "Reject model registration",
    red
)

arrow(5.8, 6.55, 4.6, 6.55)

box(
    5.8, 4.7, 4.1, 0.9,
    "S3 Candidate Registry",
    "Versioned candidate and SHA-256 checksums",
    green
)

arrow(7.85, 6.1, 7.85, 5.6, "Pass")

box(
    0.5, 4.7, 4.1, 0.9,
    "Manual Approval",
    "Developer IAM identity | Approval record",
    orange
)

arrow(5.8, 5.15, 4.6, 5.15)

box(
    0.5, 3.3, 4.1, 0.9,
    "GitHub Actions: Deployment",
    "OIDC | Approval and checksum verification",
    blue
)

arrow(2.55, 4.7, 2.55, 4.2)

box(
    5.8, 3.3, 4.1, 0.9,
    "Docker and Amazon ECR",
    "Verified container | Immutable image digest",
    orange
)

arrow(4.6, 3.75, 5.8, 3.75)

box(
    5.8, 1.9, 4.1, 0.9,
    "AWS Lambda",
    "Published deployment version 2",
    orange
)

arrow(7.85, 3.3, 7.85, 2.8)

box(
    0.5, 1.9, 4.1, 0.9,
    "Authenticated Inference",
    "Synthetic request | Version and hash checks",
    green
)

arrow(5.8, 2.35, 4.6, 2.35)

# Separate foundation model component

box(
    11, 7.5, 4.5, 0.9,
    "Synthetic Research Case",
    "Numerical probability and payment attributes",
    purple
)

box(
    11, 6.1, 4.5, 0.9,
    "Input Sanitization",
    "Allowlisted fields | Remove unapproved text",
    purple
)

arrow(13.25, 7.5, 13.25, 7.0)

box(
    11, 4.7, 4.5, 0.9,
    "Amazon Bedrock",
    "Nova Micro | Managed Converse API",
    orange
)

arrow(13.25, 6.1, 13.25, 5.6)

box(
    11, 3.3, 4.5, 0.9,
    "Output Validation",
    "Strict JSON | Supported observations only",
    purple
)

arrow(13.25, 4.7, 13.25, 4.2)

box(
    11, 1.9, 4.5, 0.9,
    "Safe Application Response",
    "Validated observations or empty fallback",
    green
)

arrow(13.25, 3.3, 13.25, 2.8)

ax.text(
    13.25, 1.48,
    "Live API unavailable; success path mock-tested.",
    ha="center",
    fontsize=8.5,
    color=red
)

ax.plot(
    [10.45, 10.45], [1.4, 8.5],
    linestyle="--",
    color="#CBD5E1"
)



plt.savefig(
    "docs/architecture.png",
    dpi=300,
    bbox_inches="tight",
    facecolor=fig.get_facecolor()
)

plt.savefig(
    "docs/architecture.pdf",
    bbox_inches="tight",
    facecolor=fig.get_facecolor()
)

plt.close(fig)

print("Architecture PNG and PDF generated successfully.")
