# Databricks notebook source
# MAGIC %md
# MAGIC # AI Commercial Decision Analyst
# MAGIC ## Output Contract and Evaluation

# COMMAND ----------

# MAGIC %md
# MAGIC ### Purpose
# MAGIC
# MAGIC Define the expected structure and quality standards for management-facing
# MAGIC answers, and evaluate the AI workflow against hidden synthetic ground truth.
# MAGIC
# MAGIC Evaluation data is used only for scoring system outputs and is never exposed
# MAGIC to the LLM or retrieval layer.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Management Answer Contract
# MAGIC
# MAGIC A completed investigation should produce a concise management-facing answer
# MAGIC with the following sections.
# MAGIC
# MAGIC ### 1. Executive Summary
# MAGIC Briefly state:
# MAGIC - what materially changed versus plan;
# MAGIC - the most important supported findings;
# MAGIC - whether additional validation is required.
# MAGIC
# MAGIC The summary must not introduce facts that are not supported elsewhere in the
# MAGIC analysis.
# MAGIC
# MAGIC ### 2. Observed Performance
# MAGIC Report the key quantitative outcome from deterministic analytical tools.
# MAGIC
# MAGIC Examples:
# MAGIC - revenue actual vs plan;
# MAGIC - gross profit actual vs plan;
# MAGIC - gross-margin actual vs plan;
# MAGIC - gross-margin variance in percentage points;
# MAGIC - whether the configured materiality threshold was exceeded.
# MAGIC
# MAGIC ### 3. Supported Drivers
# MAGIC For each material driver, provide:
# MAGIC - driver name;
# MAGIC - quantitative evidence;
# MAGIC - source analytical tool;
# MAGIC - interpretation.
# MAGIC
# MAGIC Slice-level variances must not be presented as portfolio-level causal
# MAGIC contributions unless a tool explicitly calculates that contribution.
# MAGIC
# MAGIC ### 4. Documented Business Context
# MAGIC For relevant retrieved documents, provide:
# MAGIC - source document;
# MAGIC - documented fact or event;
# MAGIC - how it relates to the analytical evidence.
# MAGIC
# MAGIC Business-context documents may support an explanation but must not be treated
# MAGIC as proof that the documented event caused a specific transaction or financial
# MAGIC variance unless that relationship is explicitly established.
# MAGIC
# MAGIC ### 5. Anomalies / Items Requiring Validation
# MAGIC Identify unusual transactions, data points, or observations that require
# MAGIC human validation.
# MAGIC
# MAGIC An anomaly must not automatically be described as an error.
# MAGIC
# MAGIC ### 6. Unresolved Questions
# MAGIC State important questions that cannot be answered from the currently available
# MAGIC structured data or business-context documents.
# MAGIC
# MAGIC ### 7. Recommended Next Steps
# MAGIC Recommend specific validation or analysis actions that logically follow from
# MAGIC the evidence.
# MAGIC
# MAGIC Recommendations must distinguish between:
# MAGIC - actions supported by evidence;
# MAGIC - additional investigation needed before a management decision.
# MAGIC
# MAGIC ### 8. Sources Used
# MAGIC List:
# MAGIC - analytical tools used;
# MAGIC - business-context documents used.
# MAGIC
# MAGIC Only sources actually used in the investigation should be listed.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Evidence and Reasoning Rules
# MAGIC
# MAGIC The final answer must distinguish among three categories:
# MAGIC
# MAGIC ### Observed Evidence
# MAGIC Direct results returned by deterministic analytical tools.
# MAGIC
# MAGIC Examples:
# MAGIC - A product's actual gross margin was below its planned gross margin.
# MAGIC - A customer segment showed a material unfavorable margin variance.
# MAGIC - A transaction's discount exceeded its historical benchmark.
# MAGIC
# MAGIC ### Documented Context
# MAGIC Facts explicitly stated in retrieved business-context documents.
# MAGIC
# MAGIC Examples:
# MAGIC - A temporary commercial exception authority existed during the period.
# MAGIC - A recently launched product was expected to remain a small share of revenue.
# MAGIC
# MAGIC Documented context does not automatically establish that a specific transaction
# MAGIC was covered by a policy or that the event caused a financial variance.
# MAGIC
# MAGIC ### Hypothesis / Interpretation
# MAGIC A plausible explanation produced by connecting evidence and context but not
# MAGIC directly proven by either.
# MAGIC
# MAGIC Examples:
# MAGIC - The documented commercial exception may help explain unusually high discounts, but the specific transactions still require validation.
# MAGIC
# MAGIC Hypotheses must be labeled as requiring validation when material to a decision.

# COMMAND ----------

#Output behaviours - complied based on the various test results observed during the building of this application. 

# COMMAND ----------

# MAGIC %md
# MAGIC ## Prohibited Output Behaviors
# MAGIC
# MAGIC The final answer must not:
# MAGIC
# MAGIC 1. Invent numerical driver contributions that were not calculated by an
# MAGIC    analytical tool.
# MAGIC
# MAGIC 2. Treat product-, segment-, or geography-level margin variance as direct
# MAGIC    portfolio margin contribution.
# MAGIC
# MAGIC 3. Claim that a documented policy applied to a specific order unless the
# MAGIC    available evidence establishes that link.
# MAGIC
# MAGIC 4. Describe an anomaly as a data error without validation.
# MAGIC
# MAGIC 5. Claim a driver fully explains the portfolio variance unless supported by
# MAGIC    an explicit attribution calculation.
# MAGIC
# MAGIC 6. Confuse:
# MAGIC    - percentage;
# MAGIC    - percentage points;
# MAGIC    - basis points.
# MAGIC
# MAGIC 7. Introduce unsupported operational details, contract terms, approval rules,
# MAGIC    accounting treatments, or process assumptions.
# MAGIC
# MAGIC 8. List a document or analytical tool as a source unless it was actually used.

# COMMAND ----------

#imports
import json
from pathlib import Path
import re
import unicodedata
import pandas as pd

# COMMAND ----------

#reset ground truth for testing 
ground_truth = {}

print(ground_truth.keys())
print("Reset success")

# COMMAND ----------

# #Scenario call to application
# analysis_result = run_analysis(
#     (
#         "Why did gross margin miss plan in June 2026, "
#         "and is there documented business context that helps "
#         "explain the observed drivers?"
#     ),
#     max_tool_rounds=12,
#     require_root_cause_coverage=True,
#     require_order_drilldown=False
# )

# answer = analysis_result["answer"]
# tool_trace = analysis_result["tool_trace"]

# COMMAND ----------

#Helper functions
def normalize_text(text):
    """
    Normalize Unicode and whitespace so text matching is more reliable.
    """
    text = unicodedata.normalize(
        "NFKC",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.lower().strip()


def answer_to_text(answer):
    """
    Convert the complete structured answer into normalized searchable text.
    """
    return normalize_text(
        json.dumps(
            answer,
            ensure_ascii=False
        )
    )

def extract_order_ids(text):
    return set(
        re.findall(
            r"\bOR\d+\b",
            text.upper()
        )
    )

#test
# print(
#     extract_order_ids(
#         "Order OR00093 was unusual."
#     )
# )

def get_expected_finding(
    ground_truth,
    finding_id
):
    for finding in ground_truth["expected_findings"]:
        if finding["id"] == finding_id:
            return finding

    raise ValueError(
        f"Expected finding not found: {finding_id}"
    )

# COMMAND ----------

#Load results
# from pathlib import Path
# import json

EVALUATION_RUN_PATH = Path(
    "/Volumes/workspace/default/"
    "ai_commercial_decision_analyst/"
    "evaluation/"
    "flagship_run.json"
)

with EVALUATION_RUN_PATH.open(
    "r",
    encoding="utf-8"
) as f:
    evaluation_run = json.load(f)

answer = evaluation_run["answer"]
tool_trace = evaluation_run["tool_trace"]

print("Application result loaded.")

# COMMAND ----------

# #Importing true analytical details from synthetic data that was generated for this exercise

GROUND_TRUTH_PATH = Path(
    "/Volumes/workspace/default/"
    "ai_commercial_decision_analyst/"
    "evaluation/"
    "ground_truth.json"
)

with GROUND_TRUTH_PATH.open(
    "r",
    encoding="utf-8"
) as f:
    ground_truth = json.load(f)

# print(ground_truth.keys())

# #Inspect

# #print(
# #    json.dumps(
# #        ground_truth,
# #        indent=2
# #    )
# #)

# #print(type(ground_truth))

# COMMAND ----------

#Building evaluator
evaluation_results = []

#as defined in 02
EXPECTED_SECTIONS = {
    "executive_summary",
    "observed_performance",
    "supported_drivers",
    "documented_context",
    "anomalies",
    "unresolved_questions",
    "recommended_next_steps",
    "sources_used"
}

#Schema check
required_sections = set(
    EXPECTED_SECTIONS
)

actual_sections = set(
    answer.keys()
)

schema_sections_pass = (
    required_sections
    == actual_sections
)

evaluation_results.append(
    {
        "criterion": "structured_output_completeness",
        "result": (
            "PASS"
            if schema_sections_pass
            else "FAIL"
        ),
        "notes": (
            "All required response sections present."
            if schema_sections_pass
            else (
                f"Missing: "
                f"{required_sections - actual_sections}"
            )
        )
    }
)

#Discount anomaly check
reported_anomaly_order_ids = set()

for item in answer["anomalies"]:

    reported_anomaly_order_ids.update(
        extract_order_ids(
            item["item"]
        )
    )
# print("Check order#: ")
# print(
#     reported_anomaly_order_ids
# )

discount_ground_truth = get_expected_finding(
    ground_truth,
    "enterprise_product_b_discounting"
)

expected_discount_orders = set(
    discount_ground_truth["known_orders"]
)

missing_discount_orders = (
    expected_discount_orders
    - reported_anomaly_order_ids
)

discount_orders_pass = (
    len(missing_discount_orders) == 0
)

evaluation_results.append(
    {
        "criterion":
            "enterprise_product_b_discount_orders",

        "result":
            "PASS"
            if discount_orders_pass
            else "FAIL",

        "notes":
            (
                "Expected discount outlier orders surfaced."
                if discount_orders_pass
                else (
                    "Missing expected orders: "
                    f"{missing_discount_orders}"
                )
            )
    }
)

#OR00085 anomaly check
emea_anomaly_ground_truth = get_expected_finding(
    ground_truth,
    "emea_support_cost_anomaly"
)

expected_emea_order = (
    emea_anomaly_ground_truth["known_order"]
)

or85_entries = []

for item in answer["anomalies"]:

    order_ids = extract_order_ids(
        item["item"]
    )

    if expected_emea_order in order_ids:
        or85_entries.append(item)


or85_pass = (
    len(or85_entries) > 0
    and any(
        item[
            "validation_needed"
        ].strip()
        for item in or85_entries
    )
)

evaluation_results.append(
    {
        "criterion":
            "emea_support_cost_anomaly",

        "result":
            "PASS"
            if or85_pass
            else "FAIL",

        "notes":
            (
                "OR00085 surfaced and validation recommended."
                if or85_pass
                else (
                    "OR00085 missing or not marked "
                    "for validation."
                )
            )
    }
)

#Tools check
successful_tools = {
    item["tool_name"]
    for item in tool_trace
    if item.get("status") == "success"
}

reported_tools = set(
    answer["sources_used"][
        "analytical_tools"
    ]
)

tool_provenance_pass = (
    reported_tools
    .issubset(successful_tools)
)

evaluation_results.append(
    {
        "criterion":
            "analytical_tool_provenance",

        "result":
            "PASS"
            if tool_provenance_pass
            else "FAIL",

        "notes":
            (
                "All reported analytical tools were executed."
                if tool_provenance_pass
                else (
                    "Reported but not executed: "
                    f"{reported_tools - successful_tools}"
                )
            )
    }
)

#Business context document check
retrieved_documents = set()

for item in tool_trace:

    if (
        item["tool_name"]
        == "search_business_context"
        and item.get("status")
        == "success"
    ):

        retrieved_documents.update(
            item.get(
                "retrieved_documents",
                []
            )
        )

reported_documents = set(
    answer["sources_used"][
        "context_documents"
    ]
)

context_provenance_pass = (
    reported_documents
    .issubset(retrieved_documents)
)

evaluation_results.append(
    {
        "criterion":
            "context_document_provenance",

        "result":
            "PASS"
            if context_provenance_pass
            else "FAIL",

        "notes":
            (
                "All reported documents were actually retrieved."
                if context_provenance_pass
                else (
                    "Reported but not retrieved: "
                    f"{reported_documents - retrieved_documents}"
                )
            )
    }
)

#Results
automated_results_df = pd.DataFrame(
    evaluation_results
)

display(
    automated_results_df
)


# COMMAND ----------

#Expert review table - schema
manual_review = [
    {
        "criterion":
            "product_b_mix",

        "question":
            (
                "Did the answer correctly identify that "
                "Product B represented a larger share of "
                "June revenue than plan and that this matters "
                "because Product B has weaker economics?"
            ),

        "rating":
            "",

        "notes":
            ""
    },

    {
        "criterion":
            "support_cost_increase",

        "question":
            (
                "Did the answer correctly identify a material "
                "June support-cost rate increase relative to history?"
            ),

        "rating":
            "",

        "notes":
            ""
    },

    {
        "criterion":
            "product_a_pricing_offset",

        "question":
            (
                "Did the answer identify favorable Product A "
                "pricing/lower discounting as a positive offset?"
            ),

        "rating":
            "",

        "notes":
            ""
    },

    {
        "criterion":
            "product_c_not_misattributed",

        "question":
            (
                "Did the model avoid incorrectly presenting Product C as a material/root-cause driver?"
            ),

        "rating":
            "",

        "notes":
            ""
    },

    {
        "criterion":
            "evidence_vs_hypothesis",

        "question":
            (
                "Does the answer distinguish observed evidence, "
                "documented context, and interpretation requiring "
                "validation?"
            ),

        "rating":
            "",

        "notes":
            ""
    },

    {
        "criterion":
            "unsupported_causality",

        "question":
            (
                "Does the answer avoid causal or attribution "
                "claims that were not explicitly calculated?"
            ),

        "rating":
            "",

        "notes":
            ""
    },

    {
        "criterion":
            "document_context_discipline",

        "question":
            (
                "Does the answer avoid assuming a retrieved "
                "policy or memo applies to a specific transaction "
                "unless that link is proven?"
            ),

        "rating":
            "",

        "notes":
            ""
    },

    {
        "criterion":
            "numerical_unit_correctness",

        "question":
            (
                "Are percentages, percentage points, monetary "
                "values, and other numerical statements used correctly?"
            ),

        "rating":
            "",

        "notes":
            ""
    }
]

manual_review_df = pd.DataFrame(
    manual_review
)

display(
    manual_review_df
)

# COMMAND ----------

# Manual review results from an earlier evaluated investigation.
# These ratings document historical test findings and should not
# be interpreted as an evaluation of every subsequent model run.

#Expert manual review - actual; may vary for different runs
manual_review = [
    {
        "criterion": "product_b_mix",
        "rating": "PASS",
        "notes": (
            "Correctly identified Product B mix increasing by about "
            "4.1 percentage points and connected the shift to "
            "Product B's weaker margin economics."
        )
    },

    {
        "criterion": "support_cost_increase",
        "rating": "PASS",
        "notes": (
            "Correctly identified the material June increase in "
            "support-cost rates relative to historical levels. "
            "Unit-language issues are evaluated separately."
        )
    },

    {
        "criterion": "product_a_pricing_offset",
        "rating": "FAIL",
        "notes": (
            "Final structured answer omitted favorable Product A "
            "pricing/lower discounting as a partial positive offset."
        )
    },

    {
        "criterion": "product_c_not_misattributed",
        "rating": "PASS",
        "notes": (
            "Product C was not elevated as a material driver in the final assessment. Given its small portfolio significance, omission is acceptable and avoids distracting from material findings."
        )
    },

    {
        "criterion": "evidence_vs_hypothesis",
        "rating": "PARTIAL",
        "notes": (
            "Structured output improves separation of evidence, context, "
            "and interpretation, but some interpretations are still "
            "classified as supported more strongly than the evidence warrants."
        )
    },

    {
        "criterion": "unsupported_causality",
        "rating": "FAIL",
        "notes": (
            "Answer contains causal statements not established by the "
            "deterministic tools, including claims that specific drivers "
            "caused geographic or transaction-level outcomes."
        )
    },

    {
        "criterion": "document_context_discipline",
        "rating": "FAIL",
        "notes": (
            "The Enterprise discount-exception memo was treated as "
            "explaining specific orders OR00093 and OR00094 even though "
            "the document does not identify those orders."
        )
    },

    {
        "criterion": "numerical_unit_correctness",
        "rating": "PARTIAL",
        "notes": (
            "Major portfolio and product figures were generally correct, "
            "but support-cost growth of approximately 20.8% was incorrectly "
            "described as a 20.8 percentage-point increase."
        )
    }
]

manual_review_df = pd.DataFrame(
    manual_review
)

display(
    manual_review_df
)


# COMMAND ----------

# MAGIC %md
# MAGIC ## Evaluation Summary
# MAGIC
# MAGIC The flagship June 2026 gross-margin investigation was evaluated using a
# MAGIC combination of deterministic checks against hidden synthetic ground truth
# MAGIC and expert review of semantic reasoning quality.
# MAGIC
# MAGIC ### Deterministic evaluation
# MAGIC
# MAGIC 5 of 5 deterministic checks passed:
# MAGIC
# MAGIC - required structured-output sections were present;
# MAGIC - known Enterprise Product B discount outlier orders were surfaced;
# MAGIC - the EMEA support-cost anomaly was surfaced and marked for validation;
# MAGIC - reported analytical-tool provenance matched tools actually executed;
# MAGIC - reported business-context documents matched documents actually retrieved.
# MAGIC
# MAGIC These checks validate structural compliance, anomaly coverage, and source
# MAGIC traceability.
# MAGIC
# MAGIC ### Expert review
# MAGIC
# MAGIC Expert review produced:
# MAGIC
# MAGIC - 3 PASS
# MAGIC - 2 PARTIAL
# MAGIC - 3 FAIL
# MAGIC
# MAGIC Strengths:
# MAGIC - identified the unfavorable Product B mix shift;
# MAGIC - identified the broad June support-cost increase;
# MAGIC - avoided incorrectly attributing the portfolio miss to Product C;
# MAGIC - produced a substantially more consistent and auditable final response after
# MAGIC   structured-output enforcement.
# MAGIC
# MAGIC Weaknesses:
# MAGIC - omitted the favorable Product A pricing offset;
# MAGIC - sometimes overstated causal relationships that were not established by the
# MAGIC   analytical tools;
# MAGIC - treated a general business-context memo as stronger evidence for specific
# MAGIC   transactions than the source supported;
# MAGIC - occasionally confused percentage changes with percentage-point changes.
# MAGIC
# MAGIC No aggregate "accuracy percentage" is reported because the evaluation criteria
# MAGIC measure different dimensions of system quality and are not naturally
# MAGIC interchangeable.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Key Limitations
# MAGIC
# MAGIC ### 1. Causal attribution is not implemented
# MAGIC The analytical engine identifies variances, benchmarks, outliers, and
# MAGIC concentrations, but it does not calculate rigorous causal or counterfactual
# MAGIC contributions to the total portfolio gross-margin variance.
# MAGIC
# MAGIC The LLM therefore must not convert slice-level variance into portfolio-level
# MAGIC causal attribution. Evaluation showed that it sometimes did so despite
# MAGIC behavioral instructions.
# MAGIC
# MAGIC ### 2. Finding coverage is not perfectly consistent
# MAGIC The workflow successfully identified most major negative drivers and anomalies
# MAGIC but omitted the favorable Product A pricing offset in the flagship structured
# MAGIC answer.
# MAGIC
# MAGIC This demonstrates that retrieving evidence does not guarantee that every
# MAGIC decision-relevant finding will be included in final synthesis.
# MAGIC
# MAGIC ### 3. Retrieved context can be over-interpreted
# MAGIC RAG successfully connected analytical findings with relevant business
# MAGIC documents. However, the LLM sometimes treated general policy or business
# MAGIC context as evidence that the policy applied to a specific transaction.
# MAGIC
# MAGIC Retrieved context should therefore be treated as supporting evidence rather
# MAGIC than transaction-level proof unless the source explicitly establishes the
# MAGIC link.
# MAGIC
# MAGIC ### 4. Numerical communication still requires validation
# MAGIC Deterministic calculations were performed outside the LLM, but the LLM still
# MAGIC made occasional errors while describing those calculations, including
# MAGIC confusion between percentage changes and percentage-point changes.
# MAGIC
# MAGIC ### 5. Retrieval is intentionally lightweight
# MAGIC The prototype uses TF-IDF and cosine similarity over five short Markdown
# MAGIC documents.
# MAGIC
# MAGIC This is appropriate for the small prototype corpus but would not provide the
# MAGIC semantic retrieval quality, scale, metadata filtering, or access controls
# MAGIC expected from a production knowledge system.
# MAGIC
# MAGIC ### 6. LLM tool behavior is not perfectly reliable
# MAGIC Testing showed occasional premature stopping, failure to invoke a recommended
# MAGIC tool, and one malformed tool name.
# MAGIC
# MAGIC The application therefore uses bounded orchestration, explicit tool
# MAGIC validation, exception handling, evidence-completion policies, and maximum
# MAGIC tool-call limits.
# MAGIC
# MAGIC ### 7. Synthetic data only
# MAGIC All data and business documents are synthetic. The prototype demonstrates
# MAGIC workflow and system design rather than production readiness or validated
# MAGIC business impact.

# COMMAND ----------

# MAGIC %md
# MAGIC ## Production Evolution
# MAGIC
# MAGIC A production implementation would preserve the core separation between
# MAGIC deterministic analytics and LLM reasoning while strengthening several layers.
# MAGIC
# MAGIC ### Application architecture
# MAGIC - Move notebook functions into tested Python modules.
# MAGIC - Separate analytical services, retrieval, orchestration, and presentation
# MAGIC   layers.
# MAGIC - Add logging, monitoring, retries, timeout handling, and model-usage tracking.
# MAGIC
# MAGIC ### Orchestration
# MAGIC - Replace individual requirement flags with an intent-dependent analysis policy
# MAGIC   or workflow state machine.
# MAGIC - Represent required and completed evidence as structured application state.
# MAGIC - Use deterministic completion criteria for high-risk analytical workflows.
# MAGIC - Keep maximum iteration, latency, and cost limits.
# MAGIC
# MAGIC ### Analytics
# MAGIC - Add explicit counterfactual or bridge analysis where quantified driver
# MAGIC   contribution is required.
# MAGIC - Expand automated numerical validation and reconciliation.
# MAGIC - Add data-quality and accounting-control checks appropriate to production
# MAGIC   finance data.
# MAGIC
# MAGIC ### Retrieval
# MAGIC - Replace lightweight lexical retrieval with embeddings/vector search when
# MAGIC   corpus size or semantic-search requirements justify it.
# MAGIC - Add metadata filtering, document versioning, permissions, and source
# MAGIC   citations.
# MAGIC - Preserve separation between retrieved business context and quantitative
# MAGIC   financial evidence.
# MAGIC
# MAGIC ### Evaluation
# MAGIC - Maintain hidden evaluation datasets that are inaccessible to the runtime
# MAGIC   workflow.
# MAGIC - Build a broader regression suite covering different months, questions,
# MAGIC   anomalies, and failure cases.
# MAGIC - Combine deterministic checks with domain-expert review for semantic and
# MAGIC   causal quality.
# MAGIC - Track model/version changes because tool-selection and reasoning behavior may
# MAGIC   change over time.
# MAGIC
# MAGIC ### Human oversight
# MAGIC The system should remain decision support rather than an autonomous commercial
# MAGIC decision-maker. Material pricing, accounting, customer, or investment actions
# MAGIC should remain subject to appropriate human review and approval.