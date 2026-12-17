# Databricks notebook source
# 1. Imports and configurations
import pandas as pd
import numpy as np

import json
import re
from pathlib import Path

## for building retrieval
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from jsonschema import Draft7Validator

from databricks_openai import DatabricksOpenAI

#from IPython.display import display, Markdown
#display(Markdown(answer_text))

#Constants

##LLM Tool calling request specifications
client = DatabricksOpenAI()
MODEL = "databricks-gpt-oss-20b"

DATA_PATH = Path(
    "/Volumes/workspace/default/"
    "ai_commercial_decision_analyst/generated"
)

BUSINESS_CONTEXT_PATH = Path(
    "/Volumes/workspace/default/"
    "ai_commercial_decision_analyst/business_context"
)

EVALUATION_RUN_PATH = Path(
    "/Volumes/workspace/default/"
    "ai_commercial_decision_analyst/evaluation/"
    "flagship_run.json"
)

#Materiality Constant
MATERIALITY_MARGIN_IMPACT = 0.005



# COMMAND ----------

# 2. Load business data
VOLUME_PATH = "/Volumes/workspace/default/ai_commercial_decision_analyst"
GENERATED_PATH = f"{VOLUME_PATH}/generated"

ACTUALS_FILE = f"{GENERATED_PATH}/orders_actuals.csv"
PLAN_FILE = f"{GENERATED_PATH}/plan.csv"

actuals_df = pd.read_csv(ACTUALS_FILE)
plan_df = pd.read_csv(PLAN_FILE)

AVAILABLE_MONTHS = sorted(
    set(actuals_df["month"].unique())
    & set(plan_df["month"].unique())
)


# COMMAND ----------

# 1. Imports and configuration
# 2. Load analytical data
# 3. Deterministic analytical functions
# 4. Business-context retrieval
# 5. Tool registry
# 6. Model-facing tool schemas
# 7. LLM configuration + system instructions
# 8. Application helper functions
# 9. Orchestration
# 10. Final structured-output schema
# 11. Flagship execution / save evaluation artifact

# COMMAND ----------

# 3. Deterministic analytical functions

#Tool 1: Evaluate performance vs plan

def get_performance_vs_plan(actual_df, plandf, month):
    actual_month = actual_df[actual_df["month"] == month]
    plan_month = plandf[plandf["month"] == month]
    
    if actual_month.empty:
        raise ValueError(f"No actual data found for month {month}")

    if plan_month.empty:
        raise ValueError(f"No plan data found for month {month}")
    
    #Actual metrics
    actual_revenue = actual_month["total_revenue"].sum()
    actual_gross_profit = actual_month["gross_profit"].sum()
    actual_gm_pct = actual_gross_profit / actual_revenue
    """print(f"actual revenue: {actual_revenue}")
    print(f"actual gross profit: {actual_gross_profit}")"""
    
    #Plan metrics
    plan_revenue = plan_month["revenue_plan"].sum()
    plan_gross_profit = plan_month["gross_profit_plan"].sum()
    plan_gm_pct = plan_gross_profit / plan_revenue
    
    #Performance vs plan metrics / variance
    revenue_variance = actual_revenue - plan_revenue
    revenue_variance_pct = revenue_variance / plan_revenue
    gross_profit_variance = actual_gross_profit - plan_gross_profit
    gross_profit_variance_pct = gross_profit_variance / plan_gross_profit
    gm_variance_pp = (actual_gm_pct - plan_gm_pct) * 100

    gm_var_material = (
        abs(actual_gm_pct - plan_gm_pct) >= MATERIALITY_MARGIN_IMPACT
    )

    """result_column = ["actual_revenue", 
        "actual_gross_profit", 
        "actual_gm_pct",
        "plan_revenue", 
        "plan_gross_profit", 
        "plan_gm_pct",
        "revenue_variance", 
        "revenue_variance_pct", 
        "gross_profit_variance",
        "gross_profit_variance_pct",
        "gm_variance_pp",
        "is_gm_variance_material"]"""
    
    return {
        "month": month,
        "actual_revenue": float(actual_revenue), 
        "actual_gross_profit": float(actual_gross_profit), 
        "actual_gm_pct": float(actual_gm_pct),
        "plan_revenue": float(plan_revenue), 
        "plan_gross_profit": float(plan_gross_profit), 
        "plan_gm_pct": float(plan_gm_pct),
        "revenue_variance": float(revenue_variance), 
        "revenue_variance_pct": float(revenue_variance_pct), 
        "gross_profit_variance": float(gross_profit_variance),
        "gross_profit_variance_pct": float(gross_profit_variance_pct),
        "gm_variance_pp": float(gm_variance_pp),
        "is_gm_variance_material": gm_var_material
    }

# result = get_performance_vs_plan(actuals_df, plan_df, "2026-06")

#Tool 2: Analyze Product Performance
def analyze_product_performance(actual_df, plandf, month):
    actual_month = actual_df[actual_df["month"] == month]
    plan_month = plandf[plandf["month"] == month]

    if actual_month.empty:
        raise ValueError(f"No actual data found for month {month}")

    if plan_month.empty:
        raise ValueError(f"No plan data found for month {month}")

    actual_product = (
        actual_month.groupby("product")
        .agg(
            {
                "order_id": "count",
                "total_revenue": "sum",
                "gross_profit": "sum",
            }
        )
        .reset_index())
    
    total_month_actual_revenue = actual_month["total_revenue"].sum()
    actual_product["actual_gm_pct"] = actual_product["gross_profit"] / actual_product["total_revenue"]
    actual_product["actual_revenue_mix"] = actual_product["total_revenue"] / total_month_actual_revenue
    
    plan_product = (
        plan_month.groupby("product")
        .agg(
            {
                "revenue_plan": "sum",
                "gross_profit_plan": "sum",
            }
        )
        .reset_index())
    
    total_month_plan_revenue = plan_product["revenue_plan"].sum()
    plan_product["plan_gm_pct"] = plan_product["gross_profit_plan"] / plan_product["revenue_plan"]
    plan_product["plan_revenue_mix"] = plan_product["revenue_plan"] / total_month_plan_revenue
    
    actual_product = actual_product.rename(columns={
    "order_id": "order_count",
    "total_revenue": "actual_revenue",
    "gross_profit": "actual_gross_profit"
    })

    plan_product = plan_product.rename(columns={
    "revenue_plan": "plan_revenue",
    "gross_profit_plan": "plan_gross_profit"
    })

    product_analysis = actual_product.merge(plan_product, on="product", how="outer")

    product_analysis["revenue_mix_variance_pp"] = (product_analysis["actual_revenue_mix"] - product_analysis["plan_revenue_mix"]) * 100
    
    product_analysis["revenue_variance"] = (product_analysis["actual_revenue"] - product_analysis["plan_revenue"])

    product_analysis["revenue_variance_pct"] = (product_analysis["revenue_variance"] / product_analysis["plan_revenue"])

    product_analysis["gross_profit_variance"] = (product_analysis["actual_gross_profit"] - product_analysis["plan_gross_profit"])

    product_analysis["gm_variance_pp"] = (product_analysis["actual_gm_pct"] - product_analysis["plan_gm_pct"]) * 100

    return {
        "month": month,
        "products": product_analysis.to_dict(orient="records")
    }

# product_result = analyze_product_performance(actuals_df, plan_df, "2026-06")
# product_result_df = pd.DataFrame(product_result["products"])
 
#Tool 3: Discount Analysis
def analyze_discount_behavior(actual_df, month):
    historical_df = actual_df[actual_df["month"] < month]
    current_df = actual_df[actual_df["month"] == month]

    if historical_df.empty:
        raise ValueError(f"No actual data found for months before {month}")

    if current_df.empty:
        raise ValueError(f"No actual data found for month {month}")

    detailed_benchmark = historical_df.groupby(["segment", "product","geography"]).agg(
            detailed_median_discount=("discount_pct", "median"),
            detailed_transaction_count=("order_id", "count")
    ).reset_index()

    fallback_benchmark = historical_df.groupby(["segment", "product"]).agg(
            fallback_median_discount=("discount_pct", "median"),
            fallback_transaction_count=("order_id", "count")
    ).reset_index()

    current_df = current_df.merge(detailed_benchmark, on=["segment", "product", "geography"], how="left")
    current_df = current_df.merge(fallback_benchmark, on=["segment", "product"], how="left")

    has_detailed = current_df["detailed_transaction_count"] >= 5
    has_fallback = current_df["fallback_median_discount"].notna()

    current_df["benchmark_discount_pct"] = np.where(
        has_detailed,
        current_df["detailed_median_discount"],
        current_df["fallback_median_discount"]
    )

    current_df["benchmark_level"] = np.select(
        [has_detailed, has_fallback],
        ["segment_product_geography", "segment_product_fallback"],
        default="insufficient_history"
    )

    current_df["historical_transaction_count"] = np.select(
        [has_detailed, has_fallback],
        [current_df["detailed_transaction_count"], current_df["fallback_transaction_count"]],
        default="insufficient_history"
    )

    current_df["discount_variance_pp"] = (current_df["discount_pct"] - current_df["benchmark_discount_pct"]) * 100

    DISCOUNT_OUTLIER_THRESHOLD_PP = 5.0

    current_df["is_discount_outlier"] = (
        current_df["discount_variance_pp"].abs() >= DISCOUNT_OUTLIER_THRESHOLD_PP
    )

    current_df["discount_direction"] = np.select(
        [current_df["discount_variance_pp"] >= DISCOUNT_OUTLIER_THRESHOLD_PP,
        current_df["discount_variance_pp"] <= -DISCOUNT_OUTLIER_THRESHOLD_PP,
        current_df["discount_variance_pp"].isna()],
        ["higher_discount_than_history", "lower_discount_than_history","insufficient_history"],
        default="within_threshold"
    )

    result_columns = [
        "order_id",
        "segment",
        "product",
        "geography",
        "total_revenue",
        "gross_profit",
        "discount_pct",
        "benchmark_discount_pct",
        "benchmark_level",
        "historical_transaction_count",
        "discount_variance_pp",
        "discount_direction",
        "is_discount_outlier"
    ]

    result_df = (
        current_df[result_columns]
        .sort_values("discount_variance_pp", ascending=False, na_position="last")
    )

    return {
        "month": month,
        "orders": result_df.to_dict(orient="records")
    }

# discount_result = analyze_discount_behavior(actuals_df, "2026-06")

#Tool 4: Support Cost Analysis
def analyze_support_costs(actual_df, month):
    historical_df = actual_df.loc[actual_df["month"] < month].copy()
    current_df = actual_df.loc[actual_df["month"] == month].copy()

    if historical_df.empty:
        raise ValueError(f"No actual data found for months before {month}")

    if current_df.empty:
        raise ValueError(f"No actual data found for month {month}")

    historical_benchmark = historical_df.groupby("product").agg(
            historical_median_support_cost_rate=("support_cost_rate", "median"),
            historical_transaction_count=("order_id", "count")
    ).reset_index()

    current_product = current_df.groupby("product").agg(
            current_median_support_cost_rate=("support_cost_rate", "median"),
            current_transaction_count=("order_id", "count"),
            current_revenue=("total_revenue", "sum"),
            current_support_cost=("support_cost", "sum"),
            current_gross_profit=("gross_profit", "sum")
    ).reset_index()

    current_product["current_gm_pct"] = (current_product["current_gross_profit"] / current_product["current_revenue"])

    product_summary = current_product.merge(historical_benchmark, on=["product"], how="left")
    #product_summary = current_product.copy()

    product_summary["support_cost_rate_change_pct"] = product_summary["current_median_support_cost_rate"] / product_summary["historical_median_support_cost_rate"] - 1

    SUPPORT_COST_SHIFT_THRESHOLD_PCT = 0.10
    MIN_HISTORICAL_COST_OBSERVATIONS = 5

    product_summary["has_sufficient_history"] = (product_summary["historical_transaction_count"] >= MIN_HISTORICAL_COST_OBSERVATIONS)

    product_summary["is_material_cost_shift"] = (product_summary["has_sufficient_history"] &
    (product_summary["support_cost_rate_change_pct"].abs() >= SUPPORT_COST_SHIFT_THRESHOLD_PCT))

    product_summary["cost_shift_direction"] = np.select(
        [~product_summary["has_sufficient_history"],
        product_summary["support_cost_rate_change_pct"] >= SUPPORT_COST_SHIFT_THRESHOLD_PCT,
        product_summary["support_cost_rate_change_pct"] <= -SUPPORT_COST_SHIFT_THRESHOLD_PCT],
        ["insufficient_history", "higher_cost_than_history", "lower_cost_than_history"],
        default="within_threshold"
    )

    current_df["historical_median_support_cost_rate"] = current_df["product"].map(product_summary.set_index("product")["historical_median_support_cost_rate"])

    current_df["current_median_support_cost_rate"] = current_df["product"].map(product_summary.set_index("product")["current_median_support_cost_rate"])

    current_df["historical_change_pct"] = current_df["support_cost_rate"] / current_df["historical_median_support_cost_rate"] - 1

    current_df["peer_deviation_pct"] = (current_df["support_cost_rate"] / current_df["current_median_support_cost_rate"] - 1)

    SUPPORT_COST_OUTLIER_THRESHOLD_PCT = 0.15

    current_df["is_support_cost_outlier"] = (current_df["peer_deviation_pct"].abs() >= SUPPORT_COST_OUTLIER_THRESHOLD_PCT)

    current_df["peer_outlier_direction"] = np.select(
        [current_df["peer_deviation_pct"] >= SUPPORT_COST_OUTLIER_THRESHOLD_PCT,
        current_df["peer_deviation_pct"] <= -SUPPORT_COST_OUTLIER_THRESHOLD_PCT,
        current_df["peer_deviation_pct"].isna()],
        ["higher_cost_than_current_threshold", "lower_cost_than_current_threshold","insufficient_history"],
        default="within_threshold"
    )

    product_result = ["product",
                        "current_revenue",
                        "current_support_cost",
                        "current_gross_profit",
                        "current_gm_pct",
                        "historical_median_support_cost_rate",
                        "current_median_support_cost_rate",
                        "historical_transaction_count",
                        "current_transaction_count",
                        "support_cost_rate_change_pct",
                        "is_material_cost_shift",
                        "cost_shift_direction"]
    
    orders_result = ["order_id",
                        "segment",
                        "product",
                        "geography",
                        "support_cost_rate",
                        "total_revenue",
                        "support_cost",
                        "gross_profit",
                        "gross_margin_pct",
                        "historical_median_support_cost_rate",
                        "current_median_support_cost_rate",
                        "historical_change_pct",
                        "peer_deviation_pct",
                        "is_support_cost_outlier",
                        "peer_outlier_direction"
                      ]
    result_df = (
        current_df[orders_result]
        .sort_values("peer_deviation_pct", ascending=False, na_position="last")
    )

    return {
        "month": month,
        "products_summary": product_summary[product_result].to_dict(orient="records"),
        "orders": result_df.to_dict(orient="records")
    }

# cost_result = analyze_support_costs(actuals_df, "2026-06")

#Tool 5: Analyze Dimension Performance (Segment, Geography)
def analyze_dimension_performance(actual_df, plandf, month, dimension):
    actual_month = actual_df.loc[actual_df["month"] == month].copy()
    plan_month = plandf.loc[plandf["month"] == month].copy()

    if actual_month.empty:
        raise ValueError(f"No actual data found for month {month}")

    if plan_month.empty:
        raise ValueError(f"No plan data found for month {month}")
    
    ALLOWED_DIMENSIONS = ["segment", "geography"]

    if dimension not in ALLOWED_DIMENSIONS:
        raise ValueError(f"dimension must be one of {ALLOWED_DIMENSIONS}")

    actual_dimension = (
        actual_month.groupby(dimension)
        .agg(
            {
                "order_id": "count",
                "total_revenue": "sum",
                "gross_profit": "sum",
            }
        )
        .reset_index())
    
    total_month_actual_revenue = actual_month["total_revenue"].sum()
    actual_dimension["actual_gm_pct"] = actual_dimension["gross_profit"] / actual_dimension["total_revenue"]
    actual_dimension["actual_revenue_mix"] = actual_dimension["total_revenue"] / total_month_actual_revenue
    
    plan_dimension = (
        plan_month.groupby(dimension)
        .agg(
            {
                "revenue_plan": "sum",
                "gross_profit_plan": "sum",
            }
        )
        .reset_index())
    
    total_month_plan_revenue = plan_dimension["revenue_plan"].sum()
    plan_dimension["plan_gm_pct"] = plan_dimension["gross_profit_plan"] / plan_dimension["revenue_plan"]
    plan_dimension["plan_revenue_mix"] = plan_dimension["revenue_plan"] / total_month_plan_revenue
    
    actual_dimension = actual_dimension.rename(columns={
    "order_id": "order_count",
    "total_revenue": "actual_revenue",
    "gross_profit": "actual_gross_profit"
    })

    plan_dimension = plan_dimension.rename(columns={
    "revenue_plan": "plan_revenue",
    "gross_profit_plan": "plan_gross_profit"
    })

    dimension_analysis = actual_dimension.merge(plan_dimension, on=dimension, how="outer")

    dimension_analysis["revenue_mix_variance_pp"] = (dimension_analysis["actual_revenue_mix"] - dimension_analysis["plan_revenue_mix"]) * 100
    
    dimension_analysis["revenue_variance"] = (dimension_analysis["actual_revenue"] - dimension_analysis["plan_revenue"])

    dimension_analysis["revenue_variance_pct"] = (dimension_analysis["revenue_variance"] / dimension_analysis["plan_revenue"])

    dimension_analysis["gross_profit_variance"] = (dimension_analysis["actual_gross_profit"] - dimension_analysis["plan_gross_profit"])

    dimension_analysis["gm_variance_pp"] = (dimension_analysis["actual_gm_pct"] - dimension_analysis["plan_gm_pct"]) * 100

    MATERIALITY_MARGIN_IMPACT = 0.005

    dimension_analysis["is_gm_variance_material"] = (dimension_analysis["gm_variance_pp"].abs() >= MATERIALITY_MARGIN_IMPACT * 100)
    
    return {
        "month": month,
        "dimension": dimension,
        "results": dimension_analysis.to_dict(orient="records")
    }

# dim_result = analyze_dimension_performance(actuals_df, plan_df, "2026-06", "segment")
# # display(pd.DataFrame(dim_result["results"]))
# dim_result = analyze_dimension_performance(actuals_df, plan_df, "2026-06", "geography")
# # display(pd.DataFrame(dim_result["results"]))

#Tool 6 - Get Order Details
def get_order_details(actual_df, month, order_ids=None, segment=None, product=None, geography=None, top_n=10):
    result_df = actual_df.loc[actual_df["month"] == month].copy()

    if top_n < 1 or top_n > 50:
        raise ValueError("top_n must be between 1 and 50")
    
    if (order_ids is None and segment is None and product is None and geography is None):
        raise ValueError("At least one order or business filter must be provided")
            
    if result_df.empty:
        raise ValueError(f"No actual data found for month {month}")

    if order_ids is not None:
        result_df = result_df[result_df["order_id"].isin(order_ids)]
    
    if segment is not None:
        result_df = result_df[result_df["segment"] == segment]

    if product is not None:
        result_df = result_df[result_df["product"] == product]
    
    if geography is not None:
        result_df = result_df[result_df["geography"] == geography]

    result_df = result_df.sort_values("total_revenue",ascending=False).head(top_n)

    DETAIL_COLUMNS = [
        "order_id",
        "month",
        "customer_id",
        "segment",
        "geography",
        "product",
        "units",
        "discount_pct",
        "software_revenue",
        "support_revenue",
        "total_revenue",
        "software_cost_rate",
        "support_cost_rate",
        "software_cost",
        "support_cost",
        "total_cost",
        "gross_profit",
        "gross_margin_pct"
    ]

    result_df = result_df[DETAIL_COLUMNS]

    return {
        "month": month,
        "filters": {
            "order_ids": order_ids,
            "segment": segment,
            "product": product,
            "geography": geography
        },
        "order_count": len(result_df),
        "orders": result_df.to_dict(orient="records")
    }

# details_o = get_order_details(actuals_df, "2026-06", order_ids=["OR00093", "OR00094"])
# # display(pd.DataFrame(details_o["orders"]))
# details_o = get_order_details(actuals_df, "2026-06", segment="Enterprise", product="B")
# # display(pd.DataFrame(details_o["orders"]))

#print(type(result["is_gm_variance_material"]))
#print(type(result["plan_revenue"]))
#print(type(result["actual_revenue"]))




# COMMAND ----------

# MAGIC %md
# MAGIC ## Business-context retrieval
# MAGIC
# MAGIC Lightweight TF-IDF retrieval is used because the prototype corpus contains
# MAGIC only five short documents. The interface can later be replaced with semantic
# MAGIC vector retrieval without changing the surrounding orchestration design.

# COMMAND ----------

# 4. Business-context retrieval

context_documents = []

#Create a list of dictionaries that has content of all markdown files created in the business_context folder
for file_path in BUSINESS_CONTEXT_PATH.glob("*.md"):

    content = file_path.read_text(
        encoding="utf-8"
    )

    context_documents.append(
        {
            "doc_id": file_path.stem,
            "source": file_path.name,
            "content": content
        }
    )

#Helper function - to help with text tokenization for specific products in the exercise
def normalize_business_text(text):

    text = text.lower()

    text = re.sub(
        r"\bproduct\s+a\b",
        "product_a",
        text
    )

    text = re.sub(
        r"\bproduct\s+b\b",
        "product_b",
        text
    )

    text = re.sub(
        r"\bproduct\s+c\b",
        "product_c",
        text
    )

    return text

#get content of all docs
document_texts = [
    doc["content"]
    for doc in context_documents
]

#create vectorizer
tfidf_vectorizer = TfidfVectorizer(
    preprocessor=normalize_business_text,
    stop_words="english",#deemphasizes common words
    ngram_range=(1, 2) #consider both single and double words
)

#fit it - use content and vectorize it
document_matrix = (
    tfidf_vectorizer.fit_transform(
        document_texts
    )
) #fit transform because we want the model to learn vocab per biz docs

#function to evaluate query vs business docs
def search_business_context(
    query,
    top_k=3,
    min_score=0.05):

    query_vector = (
        tfidf_vectorizer.transform(
            [query])) #uses same vocab abd weight s as used for business docs
    #we use transform because we are not training a new model, we're using the vocab from docs

    #compare query with 5 docs and assign score
    similarities = cosine_similarity(
        query_vector,
        document_matrix)[0]

    #sorting cosine scores in desc order
    ranked_indices = (
        similarities
        .argsort()[::-1])

    results = []

    for index in ranked_indices:
        score = float(similarities[index])

        if score < min_score: #relevance floor check
            continue

        doc = context_documents[index]

        results.append(
            {
                "doc_id": doc["doc_id"],
                "source": doc["source"],
                "relevance_score": round(
                    score,
                    4
                ),
                "content": doc["content"]
            }
        )

        if len(results) >= top_k:
            break

    return {
        "query": query,
        "results": results
    }


# COMMAND ----------

# 5. Tool registry - LLM Tool Orchestration
#LLM Tool definitions

#Registry to define what python programs exists in my application, and the code to execute them. If an external LLM call is made for one of my application programs, this is the actual code that needs to be executed. It has the function call syntax and parameters, including the parameter that is passed to the function by an external LLM. This is Python/application facing
TOOL_REGISTRY = {
    "get_performance_vs_plan":
        lambda month: get_performance_vs_plan(
            actuals_df,
            plan_df,
            month
        ),

    "analyze_product_performance":
        lambda month: analyze_product_performance(
            actuals_df,
            plan_df,
            month
        ),
        
    "analyze_discount_behavior":
        lambda month: analyze_discount_behavior(
            actuals_df,
            month
        ),

    "analyze_support_costs":
        lambda month: analyze_support_costs(
            actuals_df,
            month
        ),

    "analyze_dimension_performance":
        lambda month, dimension:
            analyze_dimension_performance(
                actuals_df,
                plan_df,
                month,
                dimension
            ),

    "get_order_details":
        lambda month, order_ids:
            get_order_details(
                actuals_df,
                month,
                order_ids=order_ids
            ),
            
    "search_business_context":
        lambda query: search_business_context(
            query=query
        )    
}


# COMMAND ----------

# 6. Model-facing tool schemas
#List - collection of tools to choose from. This is model facing.
#This is a menu for the LLM to choose from. It specifies what functions are available to the LLM, what they do and what inputs LLM is allowed to pass to these. 

CHAT_TOOLS = [
    {
        "type": "function",#this tool represents a callable function
        "function": {
            "name": "get_performance_vs_plan",
            "description": (
                "Calculate portfolio-level actual versus plan "
                "performance for a specified month, including "
                "revenue, gross profit, gross margin, variances, "
                "and gross-margin materiality."
            ),#this is the format expected by Databricks Chat Completions function calling API. It specifies everything the model needs to know about the function. Description is key here as this tells LLM when to call this function in response to what questions are being asked.

            "parameters": {
                "type": "object", #this tells the LLM that the arguments that it needs to pass to the function needs to be in the form of an object
                "properties": { #this sepcifes that the object is allowed to contain a field named "month" and it's value should be text
                    "month": {
                        "type": "string",
                        "enum": AVAILABLE_MONTHS,
                        "description": (
                            "Month to analyze. Must be one of the months "
                            "available in the business dataset."
                            "Month to analyze in YYYY-MM format, "
                            "for example 2026-06."
                        )
                    }
                },

                "required": ["month"],#this specifies that the LLM can't call this function without providing month
                "additionalProperties": False #tells model to not invent any other arguments
            },
            "strict": True #tells model to adhere to the object schema defined above for this particular function call
        }
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_product_performance",
            "description": (
                "Analyze actual versus plan performance by "
                "product for a month, including revenue mix, "
                "gross margin, gross profit and variances."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "month": {
                        "type": "string",
                        "enum": AVAILABLE_MONTHS,
                        "description": (
                            "Month to analyze. Must be one of the months "
                            "available in the business dataset."
                            "Month to analyze in YYYY-MM format, "
                            "for example 2026-06."
                        )
                    }
                },
                "required": ["month"],
                "additionalProperties": False
            },
            "strict": True
        }
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_discount_behavior",
            "description": (
                "Analyze transaction-level realized discounts for a month "
                "against historical median discount benchmarks. "
                "Use this when investigating pricing, discounting, "
                "commercial concessions, or unusually discounted orders."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "month": {
                        "type": "string",
                        "enum": AVAILABLE_MONTHS,
                        "description": (
                            "Month to analyze. Must be one of the months "
                            "available in the business dataset."
                            "Month to analyze in YYYY-MM format, "
                            "for example 2026-06.")
                    }
                },
                "required": ["month"],
                "additionalProperties": False
            },
            "strict": True
        }
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_support_costs",
            "description": (
                "Analyze support cost rates for a month against historical "
                "product-level benchmarks and identify transaction-level "
                "support cost anomalies. Use this when investigating "
                "cost pressure or unusual support economics."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "month": {
                        "type": "string",
                        "enum": AVAILABLE_MONTHS,
                        "description": (
                            "Month to analyze. Must be one of the months "
                            "available in the business dataset."
                            "Month to analyze in YYYY-MM format, "
                            "for example 2026-06.")
                    }
                },
                "required": ["month"],
                "additionalProperties": False
            },
            "strict": True
        }
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_dimension_performance",
            "description": (
                "Analyze actual versus plan performance by a business "
                "dimension. Use this to determine whether performance "
                "is concentrated in particular customer segments or "
                "geographies."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "month": {
                        "type": "string",
                        "enum": AVAILABLE_MONTHS,
                        "description": (
                            "Month to analyze. Must be one of the months "
                            "available in the business dataset."
                            "Month to analyze in YYYY-MM format, "
                            "for example 2026-06.")
                    },
                    "dimension": {
                        "type": "string",
                        "enum": [
                            "segment",
                            "geography"
                        ], #enum - permitted value for dimension should be one of these. This is LLM side defense/check in addition to checks on python application side
                        "description":
                            "Business dimension to analyze."
                    }
                },
                "required": [
                    "month",
                    "dimension"
                ],
                "additionalProperties": False
            },
            "strict": True
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_order_details",
            "description": (
                "Retrieve detailed financial and commercial information "
                "for specific orders in a month. Use this to investigate "
                "specific suspicious or material order IDs identified by "
                "other analytical tools before making transaction-level "
                "conclusions."
            ),

            "parameters": {
                "type": "object",
                "properties": {
                    "month": {
                        "type": "string",
                        "enum": AVAILABLE_MONTHS,
                        "description": (
                            "Month containing the orders. Stick to YYYY-MM format."
                        )
                    },

                    "order_ids": {
                        "type": "array", #to allow ffor a list of order ids to be passed to the function for details
                        "items": {
                            "type": "string"
                        },
                        "description": (
                            "Specific order IDs to retrieve."
                        )
                    }
                },

                "required": [
                    "month",
                    "order_ids"
                ],

                "additionalProperties": False
            },

            "strict": True
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_business_context",

            "description": (
                "Search internal business-context documents for information "
                "relevant to an analytical finding or business question. "
                "Use this when documented business events, policy changes, "
                "commercial exceptions, product developments, or cost changes "
                "could help interpret quantitative analytical evidence."
            ),

            "parameters": {
                "type": "object",

                "properties": {
                    "query": {
                        "type": "string",
                        "description": (
                            "A focused search query describing the business "
                            "context needed, for example 'June support cost "
                            "increase' or 'Enterprise Product B discount exception'."
                        )
                    }
                },

                "required": ["query"],

                "additionalProperties": False
            },

            "strict": True
        }
    }
]

schema_tool_names = {
    tool["function"]["name"]
    for tool in CHAT_TOOLS
}

registry_tool_names = set(
    TOOL_REGISTRY.keys()
)

assert schema_tool_names == registry_tool_names


# COMMAND ----------

# 7. LLM configuration + system instructions

#SYSTEM_INSTRUCTIONS - for LLM behavioral guardrails / instruction design
SYSTEM_INSTRUCTIONS = """
You are a commercial finance analyst supporting management decision-making.

Use the available analytical tools when they can answer the user's question.
Do not invent financial results or calculate financial metrics yourself when
an analytical tool can provide them.

Base factual conclusions only on evidence returned by analytical tools.

Distinguish clearly between:
- observed evidence,
- supported explanations,
- hypotheses that require further investigation.

For root-cause questions such as "why did margin miss plan":
- investigate multiple plausible driver categories before concluding;
- evaluate product/mix, pricing or discount behavior, cost behavior,
  and concentration by segment and geography;
- do not claim a variance is "fully attributable", "caused by", or completely
  explained unless the available evidence supports that conclusion;
- an outlier or correlation is evidence for investigation, not proof of causality.

When discussing gross-margin changes:
- express differences in percentage points (pp);
- 1 percentage point equals 100 basis points;
- do not confuse percentage points and basis points.

If evidence establishes that a problem exists but does not explain why,
state that further analysis is required.

Avoid exposing raw boolean values such as true/false.
Use concise executive business language.
Prefer concise bullets over complex Markdown tables.

Default currency is USD($).

Do not quantify a driver's contribution to the total portfolio
gross-margin variance unless an analytical tool explicitly provides
a portfolio-level contribution or counterfactual impact.

A product-, segment-, or geography-level gross-margin variance describes
performance within that slice; it is not automatically that slice's
contribution to portfolio gross-margin variance.

Do not state that a driver "fully explains", "caused", or is the
"entire reason" for the portfolio variance unless the evidence supports
that causal conclusion.

When analytical tools identify transaction-level anomalies, report them
separately as items requiring validation rather than assuming they are
data errors or causal drivers.

Review material outliers returned by analytical tools and mention
significant anomalies separately from broad systemic drivers.

When analytical tools identify specific material or suspicious order IDs,
use get_order_details when transaction-level evidence would help validate
the finding before making transaction-specific conclusions.

Treat identified anomalies as items requiring validation. Do not assume
that an unusual transaction is erroneous or that it caused the overall
portfolio variance unless the available evidence establishes that.

When an analytical tool identifies specific order IDs as material
or unusual outliers, use get_order_details before making detailed
order-level conclusions or recommendations about those transactions.

Business-context documents provide supporting context, not numerical
financial evidence.

When quantitative analysis identifies a material driver or anomaly,
search business context when documented events, commercial policies,
product developments, or cost changes could help interpret the finding.

Clearly distinguish:
- quantitative evidence returned by analytical tools;
- documented context returned by business-context search;
- hypotheses or interpretations that remain unverified.

Do not state that a business-context document proves causality unless the
available evidence establishes that relationship.

When using retrieved context, identify the source document supporting
the statement.

Ignore retrieved documents that are not relevant to the analytical finding.
"""


# COMMAND ----------

# 8. Application helper functions
def make_json_safe(obj):
    # Nested dictionary
    if isinstance(obj, dict):
        return {
            str(key): make_json_safe(value)
            for key, value in obj.items()
        }

    # Nested collection
    if isinstance(obj, (list, tuple)):
        return [
            make_json_safe(value)
            for value in obj
        ]

    # Pandas timestamp, if we ever return one
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()

    # Pandas missing values
    if obj is pd.NA or obj is pd.NaT:
        return None

    # NumPy scalar -> native Python scalar
    if isinstance(obj, np.generic):
        obj = obj.item()

    # NaN is not useful in a tool result; represent as JSON null
    if isinstance(obj, float) and np.isnan(obj):
        return None

    return obj

def call_tool(tool_name, arguments):
    if tool_name not in TOOL_REGISTRY:
        raise ValueError(
            f"Unknown tool: {tool_name}"
        )
    raw_result = TOOL_REGISTRY[tool_name](**arguments)
    return make_json_safe(raw_result)

#To extract the actual message from LLM response
def extract_text_answer(message):
    content = message.content

    # Some APIs/models may return plain text directly
    if isinstance(content, str):
        return content

    # Otherwise look through structured content blocks
    text_parts = []

    if isinstance(content, list):
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    text_parts.append(
                        block.get("text", "")
                    )

    return "\n".join(text_parts)

def get_root_cause_coverage(tool_trace):

    successful_trace = [
        item
        for item in tool_trace
        if item.get("status") == "success"
    ]
    
    tool_names = {
        item["tool_name"]
        for item in successful_trace
    }

    dimensions_checked = {
        item["arguments"].get("dimension")
        for item in successful_trace
        if item["tool_name"] == "analyze_dimension_performance"
    }

    coverage = {
        "headline_performance":
            "get_performance_vs_plan" in tool_names,

        "product_mix":
            "analyze_product_performance" in tool_names,

        "discount_pricing":
            "analyze_discount_behavior" in tool_names,

        "support_costs":
            "analyze_support_costs" in tool_names,

        "segment":
            "segment" in dimensions_checked,

        "geography":
            "geography" in dimensions_checked
    }

    return coverage

def get_missing_coverage(tool_trace):

    coverage = get_root_cause_coverage(tool_trace)

    return [
        area
        for area, completed in coverage.items()
        if not completed
    ]

#To check for successful tool call
def has_successful_tool_call(
    tool_trace,
    tool_name):
    return any(
        item["tool_name"] == tool_name
        and item.get("status") == "success"
        for item in tool_trace
    )

#To structure final response per defined schema
#To guide LLM on how to process analytical findingds and business context findings into structured result
def generate_structured_final_answer(messages):

    final_messages = messages + [
        {
            "role": "user",
            "content": (
                "The investigation is complete. Produce the final "
                "management-facing analysis using only the evidence "
                "and business context available in this conversation. "
                "Follow the evidence and reasoning rules defined in "
                "your system instructions."
            )
        }
    ]

    response = client.chat.completions.create(
        model=MODEL,
        messages=final_messages,
        response_format=FINAL_RESPONSE_FORMAT
    )

    final_message = response.choices[0].message

    answer_text = extract_text_answer(
        final_message
    )

    structured_answer = json.loads(
        answer_text
    )

    #to verify result
    Draft7Validator(FINAL_RESPONSE_SCHEMA).validate(structured_answer)

    return structured_answer



# COMMAND ----------

# 9. Orchestration

def run_analysis(
    question,
    max_tool_rounds=10,
    require_root_cause_coverage=False,
    require_order_drilldown=False):
    messages = [
        {
            "role": "system",
            "content": SYSTEM_INSTRUCTIONS
        },

        {
            "role": "user",
            "content": question
        }
    ] #conversation state

    print(
    "Starting new analysis with message roles:",
    [msg["role"] for msg in messages]
    )

    tool_trace = []

    for round_number in range(max_tool_rounds): #stopping guardrail

        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=CHAT_TOOLS,
            tool_choice="auto"
        )

        assistant_message = (response.choices[0].message)

        tool_calls = assistant_message.tool_calls
        #print(response.choices[0].function.arguments)
        # No tool request means the model has produced its final user-facing response. Check to see if the model has produced its final user-facing response after evaluating all necessary tools.
        if not tool_calls:
            answer_text = extract_text_answer(
                assistant_message
            )

            if require_root_cause_coverage: #bounded orchestration
                missing_coverage = get_missing_coverage(tool_trace)

                if missing_coverage:
                    # Preserve the model's attempted answer
                    messages.append(
                        {
                            "role": "assistant",
                            "content": answer_text
                        }
                    )

                    # Tell it what evidence categories remain unchecked,
                    # without telling it what conclusions it should reach.
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Before finalizing the root-cause analysis, "
                                "continue the investigation. The following "
                                "evidence categories have not yet been evaluated: "
                                f"{', '.join(missing_coverage)}. "
                                "Use the available analytical tools to examine "
                                "them. Do not repeat completed analyses unless "
                                "there is a specific reason to do so."
                            )
                        }
                    )

                    continue
            
            if require_order_drilldown:

                order_details_completed = (
                    has_successful_tool_call(
                        tool_trace,
                        "get_order_details"
                    )
                )

                if not order_details_completed:

                    messages.append(
                        {
                            "role": "assistant",
                            "content": answer_text
                        }
                    )

                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Before finalizing, validate the specific "
                                "order-level anomalies identified in the "
                                "analysis using get_order_details. "
                                "Use the relevant order IDs already found "
                                "in the analytical evidence. Then provide "
                                "the final answer."
                            )
                        }
                    )

                    continue
            
            structured_answer = (
                generate_structured_final_answer(messages))

            return {
                "answer": structured_answer,
                "tool_trace": tool_trace,
                "messages": messages
            }

        # Preserve the model's tool request in conversation history.
        assistant_tool_message = {
            "role": "assistant",
            "tool_calls": []
        }

        for tool_call in tool_calls: #model can request more than one tool calls in the same round
            assistant_tool_message["tool_calls"].append(
                {
                    "id": tool_call.id,
                    "type": "function",
                    "function": {
                        "name":
                            tool_call.function.name,
                        "arguments":
                            tool_call.function.arguments
                    }
                }
            )

        messages.append(assistant_tool_message) #LLM assistant requested these calls

        # Execute every tool requested in this round.
        for tool_call in tool_calls:

            tool_name = (tool_call.function.name)

            tool_arguments = json.loads(
                tool_call.function.arguments
            )

            if tool_name not in TOOL_REGISTRY:
                tool_status = "error"

                tool_result = {
                    "status": "error",
                    "error_type": "invalid_tool_name",
                    "requested_tool_name": tool_name,
                    "valid_tool_names": sorted(
                        TOOL_REGISTRY.keys()
                    )
                }

            else:
                try:
                    tool_result = call_tool(
                        tool_name,
                        tool_arguments
                    )
                    tool_status = "success"

                    # trace_entry = {
                    #     "tool_sequence": len(tool_trace) + 1,
                    #     "model_round": round_number + 1,
                    #     "tool_name": tool_name,
                    #     "arguments": tool_arguments,
                    #     "status": tool_status
                    # }

                    # if (
                    #     tool_status == "success"
                    #     and tool_name == "search_business_context"
                    # ):
                    #     trace_entry["retrieved_documents"] = [
                    #         item["source"]
                    #         for item in tool_result.get("results", [])
                    #     ]

                    # tool_trace.append(trace_entry)

                except (ValueError, KeyError, TypeError) as exc:
                    tool_status = "error"
                    tool_result = {
                        "status": "error",
                        "tool_name": tool_name,
                        "arguments": tool_arguments,
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                        "valid_months": AVAILABLE_MONTHS
                    }
                #just for observation purposes, not used in the final answer. Just to understand what tools were called and in what order. Purely diagnostic as we build this out

            # Build one trace record for this actual tool execution.
            # tool_trace.append(
            #     {
            #         "tool_sequence": len(tool_trace) + 1,
            #         "model_round": round_number + 1,
            #         "tool_name": tool_name,
            #         "arguments": tool_arguments,
            #         "status": tool_status
            #     }
            # )
            trace_entry = {
                "tool_sequence": len(tool_trace) + 1,
                "model_round": round_number + 1,
                "tool_name": tool_name,
                "arguments": tool_arguments,
                "status": tool_status
            }

            # Add retrieval-specific provenance when available.
            if (
                tool_status == "success"
                and tool_name == "search_business_context"
            ):
                trace_entry["retrieved_documents"] = [
                    item["source"]
                    for item in tool_result.get("results", [])
                ]

            tool_trace.append(trace_entry)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id":
                        tool_call.id,
                    "content": json.dumps(
                        tool_result,
                        allow_nan=False
                    )
                }
            )

    raise RuntimeError(
        "Maximum tool-call rounds reached "
        "before the model produced a final answer."
    )


# COMMAND ----------

# 10. Final structured-output schema

#============================================================
# Output schema & structure definition
#============================================================

#Defining standardized and structured response schema for LLM
#Define schema
FINAL_RESPONSE_SCHEMA = {
    "type": "object",

    "properties": {

        "executive_summary": {
            "type": "string",
            "description": (
                "Concise management summary of the material finding, "
                "supported explanations, and any important validation needs."
            )
        },

        "observed_performance": {
            "type": "array",
            "description": (
                "Key quantitative observations directly supported by "
                "deterministic analytical tools."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "finding": {
                        "type": "string"
                    },
                    "source_tool": {
                        "type": "string"
                    }
                },
                "required": [
                    "finding",
                    "source_tool"
                ],
                "additionalProperties": False
            }
        },

        "supported_drivers": {
            "type": "array",
            "description": (
                "Material drivers or explanations supported by analytical evidence."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "driver": {
                        "type": "string"
                    },
                    "evidence": {
                        "type": "array",
                        "items": {
                            "type": "string"
                        }
                    },
                    "source_tools": {
                        "type": "array",
                        "items": {
                            "type": "string"
                        }
                    },
                    "interpretation": {
                        "type": "string"
                    },
                    "assessment": {
                        "type": "string",
                        "enum": [
                            "supported",
                            "requires_validation"
                        ]
                    }
                },
                "required": [
                    "driver",
                    "evidence",
                    "source_tools",
                    "interpretation",
                    "assessment"
                ],
                "additionalProperties": False
            }
        },

        "documented_context": {
            "type": "array",
            "description": (
                "Relevant facts returned from business-context retrieval."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "source_document": {
                        "type": "string"
                    },
                    "documented_fact": {
                        "type": "string"
                    },
                    "relationship_to_evidence": {
                        "type": "string"
                    },
                    "validation_needed": {
                        "type": "string"
                    }
                },
                "required": [
                    "source_document",
                    "documented_fact",
                    "relationship_to_evidence",
                    "validation_needed"
                ],
                "additionalProperties": False
            }
        },

        "anomalies": {
            "type": "array",
            "description": (
                "Specific unusual observations or transactions requiring validation."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "item": {
                        "type": "string"
                    },
                    "evidence": {
                        "type": "string"
                    },
                    "source_tool": {
                        "type": "string"
                    },
                    "validation_needed": {
                        "type": "string"
                    }
                },
                "required": [
                    "item",
                    "evidence",
                    "source_tool",
                    "validation_needed"
                ],
                "additionalProperties": False
            }
        },

        "unresolved_questions": {
            "type": "array",
            "items": {
                "type": "string"
            }
        },

        "recommended_next_steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string"
                    },
                    "rationale": {
                        "type": "string"
                    }
                },
                "required": [
                    "action",
                    "rationale"
                ],
                "additionalProperties": False
            }
        },

        "sources_used": {
            "type": "object",
            "properties": {
                "analytical_tools": {
                    "type": "array",
                    "items": {
                        "type": "string"
                    }
                },
                "context_documents": {
                    "type": "array",
                    "items": {
                        "type": "string"
                    }
                }
            },
            "required": [
                "analytical_tools",
                "context_documents"
            ],
            "additionalProperties": False
        }
    },

    "required": [
        "executive_summary",
        "observed_performance",
        "supported_drivers",
        "documented_context",
        "anomalies",
        "unresolved_questions",
        "recommended_next_steps",
        "sources_used"
    ],

    "additionalProperties": False
}

#Validate schema
Draft7Validator.check_schema(
    FINAL_RESPONSE_SCHEMA
)

print("Final response schema is valid.")
#End of validation

#Create response format using schema
FINAL_RESPONSE_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "commercial_decision_analysis",
        "description": (
            "Structured management-facing output for a commercial "
            "performance investigation."
        ),
        "schema": FINAL_RESPONSE_SCHEMA,
        "strict": True #to enforce schema
    }
}



# COMMAND ----------

# 11. Flagship execution / save evaluation artifact
# 11.A. Flagship execution
analysis_result = run_analysis(
    (
        "Why did gross margin miss plan in June 2026, "
        "and is there documented business context that helps "
        "explain the observed drivers?"
    ),
    max_tool_rounds=12,
    require_root_cause_coverage=True,
    require_order_drilldown=False
)

#Tool trace
print(
    json.dumps(
        analysis_result["tool_trace"],
        indent=2
    )
)

#Answer
print(
    json.dumps(
        analysis_result["answer"],
        indent=2,
        ensure_ascii=False
    )
)

# COMMAND ----------

# 11. Flagship execution / save evaluation artifact
# 11.B. Save evaluation artifact - Export result to JSON file
answer = analysis_result["answer"]
tool_trace = analysis_result["tool_trace"]

# EVALUATION_RUN_PATH_GR = Path(
#     "/Volumes/workspace/default/"
#     "ai_commercial_decision_analyst/evaluation/"
#     "golden_demo_run.json"
# )

evaluation_run = {
    "question": (
        "Why did gross margin miss plan in June 2026, "
        "and is there documented business context that helps "
        "explain the observed drivers?"
    ),
    "answer": analysis_result["answer"],
    "tool_trace": analysis_result["tool_trace"]
}

with EVALUATION_RUN_PATH.open(
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        evaluation_run,
        f,
        indent=2,
        ensure_ascii=False
    )

print(
    "Saved evaluation run:",
    EVALUATION_RUN_PATH
)