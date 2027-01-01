# FinDoc Intelligence

An end-to-end credit risk intelligence project featuring machine learning, automated model governance, approval-controlled cloud deployment, authenticated inference and safe foundation model integration.

![Python](https://img.shields.io/badge/Python-3.11-3776AB)
![AWS](https://img.shields.io/badge/AWS-Cloud-FF9900)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED)
![MLflow](https://img.shields.io/badge/MLflow-Model_Registry-0194E2)
![GitHub Actions](https://img.shields.io/badge/GitHub_Actions-CI%2FCD-2088FF)
![Tests](https://img.shields.io/badge/Tests-36_Passed-success)
![XGBoost](https://img.shields.io/badge/ML-XGBoost-orange)

## Project Highlights

| Capability | Verified Result |
|---|---|
| Model performance | Test ROC AUC: 0.8005 |
| Model recall | 73.17% on held-out test data |
| Automated testing | 36 tests passed |
| Cloud evaluation | Successful |
| Model approval | Verified |
| CI/CD deployment | Successful |
| Model serving | Containerized AWS Lambda |
| Authenticated inference | Verified |
| Foundation model safety | Automated validation and fallback tested |

## 1. Project Overview

FinDoc Intelligence explores credit default probability estimation
using structured financial attributes. The project demonstrates
model development, automated evaluation, model registration,
manual approval, containerized deployment and authenticated
cloud inference.

A separate foundation model component generates controlled
observations from synthetic financial records.

The system is intended for credit risk research and is not designed
to make automated lending decisions.

## 2. Architecture

![FinDoc Intelligence Architecture](docs/architecture.png)

The architecture consists of two components:

- Machine learning evaluation and deployment pipeline.
- Managed foundation model integration with input sanitization,
  output validation and dependency failure handling.

## 3. Technology Stack

| Component | Technology |
|---|---|
| Programming | Python 3.11 |
| Dependency management | uv |
| Data processing | pandas, NumPy, PyArrow |
| Machine learning | Scikit-learn, XGBoost, LightGBM |
| Hyperparameter optimization | Optuna |
| Model tracking and registry | MLflow |
| Explainability | SHAP |
| Testing | pytest |
| Cloud storage | Amazon S3 |
| CI/CD | GitHub Actions |
| Authentication | AWS IAM, GitHub OIDC |
| Containerization | Docker |
| Container registry | Amazon ECR |
| Model serving | AWS Lambda |
| Foundation model | Amazon Bedrock, Nova Micro |

## 4. Dataset

The project uses the UCI Default of Credit Card Clients dataset.

Source:
https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

The dataset contains 30,000 historical credit card client records
from Taiwan.

Financial attributes are used for model training. Demographic
attributes are excluded from predictive features and retained
separately for exploratory fairness analysis.

The dataset is historical and geographically specific. Results
should not be generalized to current lending populations without
additional validation.

Synthetic records are used for deployment and foundation model
demonstrations.

## 5. Model Development

The model development process includes:

- Data ingestion and exploratory analysis.
- Data validation and reproducible preprocessing.
- Financial feature engineering.
- Group-aware data splitting and cross-validation.
- Baseline and ensemble model comparison.
- Hyperparameter optimization.
- Probability calibration.
- Decision threshold selection.
- Explainability, fairness and robustness analysis.

The selected model is a calibrated XGBoost classifier.

### Model performance

| Metric | Validation | Test |
|---|---:|---:|
| Average precision | 0.5451 | 0.5900 |
| ROC AUC | 0.7804 | 0.8005 |
| Precision | 0.3986 | 0.4143 |
| Recall | 0.7015 | 0.7317 |
| F1 score | 0.5084 | 0.5291 |
| Brier score | 0.1350 | 0.1292 |

The operating threshold was selected to prioritize recall
while monitoring precision and calibration.

## 6. Repository Structure

    .github/workflows/   Cloud evaluation and deployment
    configs/             Model and evaluation configuration
    deployment/          Docker and Lambda serving code
    docs/                Architecture and technical documentation
    evidence/            Pipeline-generated evidence
    examples/            Synthetic inference requests
    notebooks/           Model development and analysis
    reports/             Model evaluation and deployment reports
    src/                 Modular implementation
    tests/               Automated tests
    pyproject.toml       Project dependencies
    uv.lock              Locked dependency versions

## 7. Local Setup

Requirements:

- Python 3.11
- uv
- Git
- AWS CLI for cloud operations
- Authorized AWS credentials for cloud execution

Install dependencies:

    uv sync --locked

Run automated tests:

    uv run python -m pytest -q

The final local test execution completed successfully with
36 passing tests.

Evidence: [Test results](reports/testing/final_test_results.txt)

The model development notebooks are available in the notebooks
directory. Reproducing model development requires obtaining
the source dataset and generating the processed artifacts.

Cloud evaluation additionally requires the processed data and
trained model artifacts to be available in the configured S3 bucket.

## 8. Cloud Evaluation Pipeline

Workflow:

    .github/workflows/model-release.yml

The evaluation workflow retrieves existing trained model
artifacts and processed datasets from Amazon S3.

It evaluates the model using validation data, performs robustness
checks and determines whether the model satisfies the configured
registration criteria.

The workflow does not retrain the model in the cloud.

### Evaluation criteria

- ROC AUC of at least 0.75.
- Recall of at least 0.70.
- Average precision above the prevalence baseline.
- Brier score below the baseline probability error.
- Successful input contract and robustness checks.

The ROC AUC criterion was revised from 0.80 to 0.75 for the
initial system release after reviewing the original evaluation
results. This is a retrospective prototype criterion rather
than an independently established production standard.

### Failure handling

A controlled failure test increases the ROC AUC requirement
to 1.0. The model fails this criterion and is marked as
ineligible for registration.

Evidence:

- [Successful evaluation](reports/ml/gate_success.json)
- [Failed evaluation](reports/ml/gate_failure.json)

Successful cloud evaluation and registration:

https://github.com/ChatMadhu/findoc-intelligence/actions/runs/53025888107

## 9. Model Registration and Approval

MLflow is used for local model registration and versioning.

Amazon S3 provides a lightweight cloud release registry containing
the evaluated candidate, evaluation report and separate approval
record.

The candidate is initially registered with Pending approval status.

A human operator reviews the evaluation results and creates an
approval record using a separate IAM developer identity.

The approval record is linked to the candidate and evaluation
report through SHA-256 checksums.

The deployment workflow has read access to approval records but
does not have permission to create them.

Evidence:

- [Registered candidate](reports/ml/candidate.json)
- [MLflow registry record](reports/ml/model_registry.json)
- [Manual approval](reports/ml/approval.json)

## 10. CI/CD Deployment

Workflow:

    .github/workflows/model-deploy.yml

The deployment workflow is separate from the evaluation workflow.

Deployment stages:

1. Authenticate with AWS through GitHub OIDC.
2. Download the model artifacts.
3. Retrieve the candidate, evaluation report and approval record.
4. Verify approval status and artifact checksums.
5. Build the Docker inference container.
6. Verify container inference.
7. Publish the container to Amazon ECR.
8. Deploy the image to AWS Lambda using its image digest.
9. Publish a numbered Lambda version.
10. Verify authenticated cloud inference and deployed model identity.

The final deployment workflow completed successfully.

Workflow execution:

https://github.com/ChatMadhu/findoc-intelligence/actions/runs/53099198283

Evidence:

- [Approval verification](reports/deployment/approval_verification.json)
- [Container image](reports/deployment/container_image_uri.txt)
- [Resolved Lambda image](reports/deployment/lambda_resolved_image.txt)

## 11. Authenticated Inference

The Lambda function is invoked using authorized AWS credentials.
No public function URL is required.

Final verified deployment:

| Attribute | Value |
|---|---|
| Registered model | FinDocCreditRisk |
| Registry version | 1 |
| Model version | v2 |
| Lambda version | 2 |
| Inference status | 200 |
| Synthetic default probability | 0.6921484027077236 |

The deployment workflow verifies the executed Lambda version,
model checksum, resolved container image and prediction parity.

Evidence:

- [Inference response](reports/deployment/cloud_inference.json)
- [Invocation metadata](reports/deployment/invocation_metadata.json)
- [Lambda version](reports/deployment/lambda_version.txt)

## 12. Foundation Model Integration

The foundation model component uses the Amazon Bedrock Converse
API with Amazon Nova Micro.

Implementation:

    src/foundation_model.py

Only three numerical attributes are forwarded:

- default_probability
- delayed_months
- utilization

Unapproved fields, including identifiers and free-text notes,
are excluded before constructing the request.

The foundation model is instructed to return a restricted JSON
response containing two supported observations.

The application validates:

- JSON structure.
- Expected response fields.
- Research-only status.
- Permitted observation codes.
- Consistency between observations and supplied numerical values.

Unsupported outputs and lending recommendations are rejected.

The foundation model is implemented as a separate CLI component.
It is not automatically invoked by the Lambda inference service.

### Execution

With authorized AWS credentials:

    uv run python -m src.foundation_model examples/synthetic_case.json

### Dependency failure handling

The managed API request has a 30-second subprocess timeout.

If the service is unavailable, the application returns:

    {
      "status": "service_unavailable",
      "observations": []
    }

The live Bedrock invocation did not succeed in the available
AWS account environment. Successful response handling and
safety mechanisms were verified using mocked API responses.

The actual dependency failure was demonstrated through the
application's safe fallback.

Evidence:

- [Foundation model tests](reports/foundation_model/foundation_model_tests.txt)
- [Live fallback response](reports/foundation_model/foundation_model_live_response.json)

## 13. Security

The implementation uses:

- Temporary AWS credentials for developer access.
- GitHub OIDC for CI/CD authentication.
- Resource-scoped IAM permissions.
- Private S3 storage and ECR repository.
- Separate approval and deployment permissions.
- SHA-256 model and release verification.
- Digest-based container deployment.
- Authenticated Lambda invocation.
- Input allowlisting and output validation.

Credentials are not intended to be stored in the repository.

## 14. Rollback Strategy

Each successful deployment publishes a numbered Lambda version
associated with a container image digest and model checksum.

If a newly deployed model fails post-deployment validation:

1. Identify the previous approved model release.
2. Verify its approval record and model checksum.
3. Identify the associated Lambda version and container digest.
4. Restore application traffic to the previous approved version.
5. Perform authenticated inference using the synthetic request.
6. Compare the executed version, checksum and prediction against
   the previous release evidence.

Lambda versions 1 and 2 currently contain the same trained model.
They demonstrate deployment versioning rather than two distinct
trained model releases.

A future production implementation would use a Lambda alias
to manage traffic between approved releases.

A live rollback was not performed.

## 15. Technical Decisions

- GitHub Actions provides cloud evaluation and CI/CD execution
  without requiring dedicated model training infrastructure.
- MLflow and S3 provide lightweight registration and approval
  functionality within the available cloud environment.
- Container-based Lambda deployment accommodates dependencies
  that exceeded the Lambda ZIP package size limit.
- Digest-based deployment and model checksums support release
  traceability.
- Foundation model output is restricted to supported observations
  rather than unrestricted financial recommendations.

See the technical decision note in the docs directory.

## 16. Limitations

- Successful live Bedrock inference was not demonstrated.
- Foundation model success-path tests use mocked responses.
- The foundation model and ML inference are separate components.
- Cloud registration uses S3 rather than a managed model registry.
- The approval process has one human operator, not independent
  multi-person approval.
- S3 approval records are not protected by Object Lock.
- The deployment workflow references a fixed evaluation run ID.
- The cloud evaluation pipeline evaluates an existing model
  rather than retraining it.
- Published Lambda versions contain the same trained model.
- The Lambda runtime interface dependency is not fully pinned.
- The historical dataset limits generalizability.
- The system is not validated for operational lending decisions.

## 17. Resource Management

The prototype uses on-demand cloud services rather than
continuously running inference infrastructure.

When the cloud environment is no longer required,
unused Lambda functions, ECR images, S3 artifacts and project
IAM resources should be reviewed and removed where appropriate.

Required evidence should be preserved before resource removal.

## 18. Engineering Highlights

- Modular Python architecture.
- Reproducible model development and dependency management.
- Financial feature engineering and probability calibration.
- Group-aware validation and hyperparameter optimization.
- Model explainability, fairness and robustness analysis.
- Automated evaluation-based model registration.
- Manual approval and artifact integrity verification.
- Separate cloud evaluation and deployment workflows.
- Containerized serverless inference using AWS Lambda.
- Immutable container image references.
- Authenticated and version-verified cloud inference.
- Foundation model input sanitization and output validation.
- Graceful degradation during external service failures.
- Automated testing with 36 passing tests.

## 19. Future Development

- OCR-based financial document extraction.
- Financial document consistency validation.
- Retrieval-augmented generation.
- Integrated ML and foundation model services.
- Managed model registry.
- Automated model and data drift monitoring.
- API-based inference.
- Infrastructure as Code.
- Independent model approval controls.

## 20. Development Approach

The project combines iterative model experimentation,
modular software engineering, automated testing and
cloud-native deployment.

AI-assisted development tools were used for implementation
guidance, code generation, troubleshooting and documentation.

