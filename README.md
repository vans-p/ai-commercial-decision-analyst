# AI Commercial Decision Analyst

### Applying Generative AI to Commercial Finance and Business Decision Support

An independent, AI-enabled decision-support prototype that combines deterministic financial analytics with large language model (LLM) function calling, retrieval-augmented generation (RAG), controlled workflow orchestration and structured evaluation.

Developed in Python using Databricks Free Edition and entirely synthetic business data. No real company data was used for this project. 

## 1. Business Problem

Commercial finance and strategy teams regularly assess business performance against financial plans, investigate material deviations and identify areas requiring management attention.

While traditional reporting and dashboards effectively communicate what happened, investigating why performance deviated from expectations often requires additional manual analysis, transaction-level investigation and business context.

Drawing on my experience across commercial finance, sales strategy and analytics, I developed this prototype to explore how generative AI could augment that investigative process.

The selected use case focuses on gross-margin underperformance within a fictional B2B technology subscription and services business.

## 2. Solution

The application enables a business user to submit a natural-language question such as:

> Why did gross margin miss plan in June 2026, and is there documented business context that helps explain the observed drivers?

The workflow investigates:

- Revenue, gross profit and gross margin against plan.
- Product performance and revenue mix.
- Discount behavior against historical benchmarks.
- Support-cost trends and transaction-level anomalies.
- Customer segment and geography performance.
- Relevant business-context documents.

It synthesizes the evidence into a structured management-facing response containing key findings, supporting evidence, potential drivers, anomalies requiring validation and recommended next steps.

The objective is to reduce manual investigative effort and support informed business decisions while retaining human judgment and accountability.

## 3. Solution Architecture

The architecture deliberately separates deterministic financial calculations from generative AI capabilities.

| Component                        | Responsibility                                                                                             |
| -------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| Deterministic analytics          | Python-based financial calculations, variance analysis, historical benchmarking and anomaly identification |
| LLM function calling             | Natural-language interpretation, analytical tool selection and dynamic investigation                       |
| Business-context retrieval (RAG) | Retrieval of relevant documents using Term Frequency–Inverse Document Frequency (TF-IDF) and cosine similarity                                         |
| Bounded orchestration            | Application-managed conversation state, tool execution, evidence-completion checks and iteration limits    |
| Structured outputs               | Consistent, machine-readable responses governed by JSON Schema                                             |
| Evaluation                       | Automated validation and domain-informed manual assessment                                                 |

The LLM requests analytical actions, while the Python application controls and executes the underlying functions. The model does not directly calculate financial metrics or independently access the underlying datasets.

The prototype was developed using Databricks-hosted notebooks, managed storage and a hosted foundation model API.

## 4. Illustrative Business Scenario

The synthetic June 2026 scenario was deliberately designed to contain multiple commercial drivers, favorable offsets and transaction-level anomalies.

| Portfolio metric     |               June 2026 |
| -------------------- | ----------------------: |
| Planned gross margin |                  60.00% |
| Actual gross margin  |                  55.75% |
| Variance             | −4.25 percentage points |

The investigation examines evidence associated with:

- Revenue mix shifting toward a lower-margin product.
- Unusually high discounts on selected Enterprise transactions.
- Increasing support-service cost rates.
- Favorable pricing offsets.
- Individual transaction anomalies requiring further validation.

Business-context documents provide additional information on commercial policies, product developments and supplier cost changes.

The application is designed to distinguish observed financial evidence from potential business explanations, without treating documented policies as proof of transaction-specific causality.

## 5. Reliability and Guardrails

A central objective of the project was to understand and address the reliability challenges associated with AI-enabled financial decision support.

| Failure Mode or Reliability Risk                                        | Control or mitigation                                        |
| ------------------------------------------------------------ | ------------------------------------------------------------ |
| Premature investigation completion                           | Application-enforced evidence-coverage checks                |
| Invalid or malformed tool requests                           | Controlled tool registry and corrective error feedback       |
| Incomplete transaction-level investigation                   | Configurable drill-down requirements                         |
| Uncontrolled investigation loops                             | Maximum investigation-round limits                           |
| Inconsistent response formats                                | Structured outputs and JSON Schema validation                |
| Unsupported causal claims and numerical communication errors | Evidence-grounding instructions, evaluation and human review |

These controls improve workflow reliability but do not eliminate incorrect interpretations or unsupported conclusions.

An important design principle is to provide the LLM with flexibility where it adds value while retaining deterministic application control where consistency and reliability matter.

## 6. Evaluation Framework

The synthetic dataset was designed with known commercial patterns and anomalies to enable meaningful evaluation. These scenarios are entirely fictional and do not represent the actual performance or commercial practices of any company.

A hidden ground-truth reference file was maintained separately from the runtime application to avoid exposing expected findings to the LLM.

Evaluation combined two complementary approaches:

**Automated validation**

- Completeness of required response sections.
- Identification of known discount anomalies.
- Identification of the known support-cost anomaly and its need for validation.
- Verification that referenced analytical tools were successfully executed.
- Verification that referenced business documents were actually retrieved.

**Domain-informed manual review**

- Identification of material commercial drivers and favorable offsets.
- Numerical accuracy and interpretation.
- Evidence-versus-hypothesis discipline.
- Appropriate interpretation of business-context documents.
- Avoidance of unsupported causal conclusions.

In one evaluated investigation, all five automated checks passed. Manual review identified both successful findings and limitations, including incomplete coverage of favorable offsets, numerical communication errors and causal overstatement.

These results reinforced an important distinction: successful tool execution and structural validation do not necessarily establish analytical correctness.

No aggregate accuracy or productivity improvement is claimed.

## 7. My Contribution

I designed and developed this independent project from business problem definition through prototype implementation and evaluation.

My contributions included:

- Defining the commercial decision-support use case and functional requirements.
- Designing business assumptions, product economics and synthetic financial datasets.
- Translating commercial-finance investigation methodologies into reusable analytical functions.
- Designing the hybrid architecture, tool interfaces, workflow controls and evaluation methodology.
- Testing the application, investigating failures and iteratively refining its behavior.
- Assessing the business relevance, reliability and limitations of the generated findings.

I used AI-assisted development, particularly when learning and implementing LLM integration, function calling and retrieval techniques. I adapted, tested and validated the assisted implementation against the project's requirements rather than treating generated code or outputs as inherently correct.

## 8. Key Learnings

The project reinforced several principles relevant to enterprise AI adoption:

- Generative AI can augment conventional analytics through flexible investigation, contextual retrieval and information synthesis.
- Deterministic business logic remains important where numerical accuracy and consistency are required.
- Application-level controls are necessary when prompt-based instructions alone are insufficient.
- AI evaluation must assess business and analytical correctness, not simply successful technical execution.
- Human oversight remains important when findings inform material commercial decisions.

## 9. Scope and Limitations

This is an independent functional prototype, not an enterprise production deployment.

- All financial data and business-context documents are synthetic.
- No confidential employer or customer data was used.
- The analytical scope focuses on monthly gross-margin investigation.
- Retrieval uses a small document collection and lightweight lexical search.
- The application identifies potential financial drivers but does not implement a formal margin-attribution bridge or establish causality.
- Enterprise-scale processing, production security, governance, monitoring and integrations remain outside the current scope.
- Productivity improvements have not been formally measured.

## 10. Technology Stack

- **Development environment:** Databricks Free Edition
- **Programming and analytics:** Python, pandas, NumPy
- **AI integration:** Hosted LLM API, function calling
- **Retrieval:** scikit-learn, TF-IDF, cosine similarity
- **Validation and evaluation:** JSON Schema, deterministic Python checks and domain-informed review

## Repository Status

The functional prototype has been implemented and tested in Databricks Free Edition.

This repository contains the project documentation and source notebooks covering synthetic data generation, analytical functions, LLM integration, retrieval, orchestration and evaluation.

The notebooks retain explanatory development comments and are provided to demonstrate the prototype's implementation and design decisions. Environment-specific configuration is required to reproduce the workflow.
