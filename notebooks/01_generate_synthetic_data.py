# Databricks notebook source
#VOLUME_PATH = "/Volumes/workspace/default/ai_commercial_decision_analyst"

#dbutils.fs.mkdirs(f"{VOLUME_PATH}/generated")
#dbutils.fs.mkdirs(f"{VOLUME_PATH}/business_context")
#dbutils.fs.mkdirs(f"{VOLUME_PATH}/evaluation")


# COMMAND ----------

#display(dbutils.fs.ls(VOLUME_PATH))


# COMMAND ----------

# MAGIC %md
# MAGIC # Synthetic Data Generation
# MAGIC
# MAGIC This notebook creates the synthetic business environment used by the
# MAGIC AI Commercial Decision Analyst prototype.
# MAGIC
# MAGIC ## Design principles
# MAGIC - Actuals are generated at order-line level.
# MAGIC - Plan exists at aggregate business cuts.
# MAGIC - Financial metrics are calculated deterministically.
# MAGIC - Months 1-5 establish historical/reference behavior.
# MAGIC - Month 6 contains the flagship performance scenario.
# MAGIC - The synthetic data contains deliberate drivers, a red herring, and a data-quality anomaly.

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Business Configuration
# MAGIC
# MAGIC The following configuration defines the baseline economics and business structure used to generate the synthetic company.
# MAGIC
# MAGIC These values represent modeling assumptions rather than observed data.
# MAGIC
# MAGIC Key principles:
# MAGIC - Months 1-5 represent normal historical behavior.
# MAGIC - Month 6 is the flagship investigation period.
# MAGIC - Product, segment, and geography mix assumptions are approximate targets.
# MAGIC - Gross margin is calculated from generated revenue and cost, not hard-coded.
# MAGIC - Discount is an observed commercial lever and has no plan.

# COMMAND ----------

import pandas as pd
import numpy as np

RANDOM_SEED = 42


# COMMAND ----------

# CONFIGURATION

rng = np.random.default_rng(RANDOM_SEED)

NUM_CUSTOMERS = 55

PRODUCTS = ["A", "B", "C"]
SEGMENTS = ["Enterprise", "Commercial", "Startup"]
GEOGRAPHIES = ["NAMER", "EMEA", "APJ"]

MONTHS = [
    "2026-01",
    "2026-02",
    "2026-03",
    "2026-04",
    "2026-05",
    "2026-06"
]

REFERENCE_MONTHS = MONTHS[:-1]
FLAGSHIP_MONTH = MONTHS[-1]

values = [0.65, 0.32, 0.03]
PRODUCT_REVENUE_MIX_TARGET = dict(zip(PRODUCTS, values))

values = [0.45, 0.30, 0.25]
SEGMENT_REVENUE_MIX_TARGET = dict(zip(SEGMENTS, values))

#SEGMENT_REVENUE_MIX_TARGET = {
#    "Enterprise": 0.45,
#   "Commercial": 0.30,
#    "Startup": 0.25
#}

values = [0.43, 0.39, 0.18]
GEOGRAPHY_REVENUE_MIX_TARGET = dict(zip(GEOGRAPHIES, values))

#GEOGRAPHY_REVENUE_MIX_TARGET = {
#    "NAMER": 0.43,
#    "EMEA": 0.39,
#    "APJ": 0.18
#}

values = [0.70, 0.45, 0.55]
PRODUCT_NORMAL_GM = dict(zip(PRODUCTS, values))

#PRODUCT_NORMAL_GM = {
#    "A": 0.70,
#    "B": 0.45,
#    "C": 0.55
#}

values = [10000, 12000, 9500]
SOFTWARE_LIST_PRICE = dict(zip(PRODUCTS, values))

#SOFTWARE_LIST_PRICE = {
#    "A": 10000,
#    "B": 12000,
#    "C": 9500
#}

values = [2500, 3500, 2500]
SUPPORT_LIST_PRICE = dict(zip(PRODUCTS, values))

#SUPPORT_LIST_PRICE = {
#    "A": 2500,
#    "B": 3500,
#    "C": 2500
#}

values = [900, 2000, 1300]
SOFTWARE_COST_RATE = dict(zip(PRODUCTS, values))

#SOFTWARE_COST_RATE = {
#    "A": 900,
#    "B": 2000,
#    "C": 1300
#}

values = [450, 1100, 700]
SUPPORT_COST_RATE = dict(zip(PRODUCTS, values))

#SUPPORT_COST_RATE = {
#    "A": 450,
#    "B": 1100,
#    "C": 700
#}

values = [0.66, 0.585, 0.60]
BASE_DISCOUNT_BY_SEGMENT = dict(zip(SEGMENTS, values))

#BASE_DISCOUNT_BY_SEGMENT = {
#    "Enterprise": 0.66,
#    "Commercial": 0.585,
#    "Startup": 0.60
#}

values = [-0.01, 0.01, 0]
DISCOUNT_ADJUSTMENT_BY_PRODUCT = dict(zip(PRODUCTS, values))

#PRODUCT_ADJUSTMENT = {
#    "A": -0.01,
#    "B": 0.01,
#    "C": 0
#}

values = [0, 0.01, -0.01]
DISCOUNT_ADJUSTMENT_BY_GEOGRAPHY = dict(zip(GEOGRAPHIES, values))

#DISCOUNT_ADJUSTMENT_BY_GEOGRAPHY = {
#    "NAMER": 0,
#    "EMEA": 0.01,
#    "APJ": -0.01
#}

DISCOUNT_STD_DEV = 0.025
MIN_DISCOUNT = 0.40
MAX_DISCOUNT = 0.85

MATERIALITY_MARGIN_IMPACT = 0.005
SHARE_OF_TOTAL_MISS = 0.10

VOLUME_PATH = "/Volumes/workspace/default/ai_commercial_decision_analyst"

GENERATED_PATH = f"{VOLUME_PATH}/generated"
BUSINESS_CONTEXT_PATH = f"{VOLUME_PATH}/business_context"
EVALUATION_PATH = f"{VOLUME_PATH}/evaluation"



# COMMAND ----------

# Validate

assert NUM_CUSTOMERS == 55

assert np.isclose(sum(PRODUCT_REVENUE_MIX_TARGET.values()),1)

assert np.isclose(sum(SEGMENT_REVENUE_MIX_TARGET.values()),1)

assert np.isclose(sum(GEOGRAPHY_REVENUE_MIX_TARGET.values()),1)

assert len(MONTHS) == 6

#print(REFERENCE_MONTHS)
#print(FLAGSHIP_MONTH)
assert FLAGSHIP_MONTH == "2026-06"

#static_var_list = ["A", "B", "C"]
#def check_product (actual_list, static_list) -> bool:
#    return all(var in actual_list for var in static_list)

assert set(SOFTWARE_LIST_PRICE) == set(PRODUCTS)
assert set(SUPPORT_LIST_PRICE) == set(PRODUCTS)
assert set(SOFTWARE_COST_RATE) == set(PRODUCTS)
assert set(SUPPORT_COST_RATE) == set(PRODUCTS)

assert all(0 <= value <= 1 for value in PRODUCT_NORMAL_GM.values()) #removed True

assert all(0 <= value <= 1 for value in BASE_DISCOUNT_BY_SEGMENT.values()) #removed True

assert DISCOUNT_STD_DEV > 0
assert 0 <= MIN_DISCOUNT < MAX_DISCOUNT <= 1

assert all(value > 0 for value in SOFTWARE_LIST_PRICE.values())
assert all(value > 0 for value in SUPPORT_LIST_PRICE.values())
assert all(value > 0 for value in SOFTWARE_COST_RATE.values())
assert all(value > 0 for value in SUPPORT_COST_RATE.values())

print("Configuration validation passed.")

# COMMAND ----------

# Economics Sanity Check

rows_list = []

for key, value in SOFTWARE_LIST_PRICE.items():
    p_data = {
        "Product": key,
        "Total_List_Price": SOFTWARE_LIST_PRICE[key] + SUPPORT_LIST_PRICE[key],
        "Total_Cost_Rate": SOFTWARE_COST_RATE[key] + SUPPORT_COST_RATE[key]
    }
    rows_list.append(p_data)

df = pd.DataFrame(rows_list)

DIAGNOSTIC_DISCOUNT = 0.60
df['NET_REVENUE'] = df['Total_List_Price'] * (1-DIAGNOSTIC_DISCOUNT)
df['Implied_GM'] = (df['NET_REVENUE'] - df['Total_Cost_Rate']) / df['NET_REVENUE'] 

print(df)

# COMMAND ----------

# DBTITLE 1,Cell 9
#Generating customer master

values = [15, 20, 20]
CUSTOMER_COUNT_BY_SEGMENT = dict(zip(SEGMENTS, values))

#print(CUSTOMER_COUNT_BY_SEGMENT)

values = [24, 21, 10]
CUSTOMER_COUNT_BY_GEOGRAPHY = dict(zip(GEOGRAPHIES, values))

values = [2.0, 1.0, 0.83]
CUSTOMER_SIZE_MEAN_BY_SEGMENT = dict(zip(SEGMENTS, values))

CUSTOMER_SIZE_STD_DEV = 0.20

def generate_customers(rng):
    CUSTOMER_IDS = [f"C{i:03d}" for i in range(1, NUM_CUSTOMERS+1)]
    
    SEGMENT_LIST = [key for key, value in CUSTOMER_COUNT_BY_SEGMENT.items() for _ in range(value)]
    
    rng.shuffle(SEGMENT_LIST)
    
    GEOGRAPHY_LIST = [key for key, value in CUSTOMER_COUNT_BY_GEOGRAPHY.items() for _ in range(value)]
    
    rng.shuffle(GEOGRAPHY_LIST)
    
    c_data = zip(CUSTOMER_IDS, SEGMENT_LIST, GEOGRAPHY_LIST)

    c_datadf = pd.DataFrame(c_data, columns=['customer_id', 'segment', 'geography'])

    target_means =c_datadf['segment'].map(CUSTOMER_SIZE_MEAN_BY_SEGMENT).to_numpy()

    c_datadf['customer_size_factor'] = np.clip(
        rng.normal(
            loc = target_means,
            scale = CUSTOMER_SIZE_STD_DEV
        ),
        0.25,
        None
    )

    #c_datadf['Customer_Size_Factor'] = c_datadf.apply(
    #    lambda row: rng.normal(
    #        loc = row['targetmean'],
    #        scale = CUSTOMER_SIZE_STD_DEV
    #    ),
    #    axis=1
    #)
    
    #c_datadf = c_datadf.drop(columns=['targetmean'])
    #print(c_datadf)
    return c_datadf

#Generating customers
customer_rng = np.random.default_rng(RANDOM_SEED + 1)
customers_df = generate_customers(customer_rng)

#Validations

assert len(customers_df) == NUM_CUSTOMERS
assert customers_df['customer_id'].nunique() == NUM_CUSTOMERS
assert not customers_df.isna().values.any()
assert set(customers_df['segment']) == set(SEGMENTS)
assert set(customers_df['geography']) == set(GEOGRAPHIES)
#print(customers_df['Customer_Size_Factor'])
assert (customers_df['customer_size_factor'] > 0).all()


assert customers_df['segment'].value_counts().to_dict() == CUSTOMER_COUNT_BY_SEGMENT
assert customers_df['geography'].value_counts().to_dict() == CUSTOMER_COUNT_BY_GEOGRAPHY

print("Customer generation passed.")


# COMMAND ----------

#display(customers_df.head(10))


# COMMAND ----------


#display(customers_df.groupby("segment")["customer_size_factor"].agg(["count", "mean", "min", "max"]))

# COMMAND ----------

pd.crosstab(
    customers_df["segment"],
    customers_df["geography"]
)

# COMMAND ----------

# DBTITLE 1,Cell 13

#Order Generation

#Order frequency
ORDER_COUNT_OPTIONS_BY_SEGMENT = {
    "Enterprise": [1,2,3],
    "Commercial": [1,2],
    "Startup":[1]
}

ORDER_COUNTY_PROB_BY_SEGMENT = {
    "Enterprise": [0.1,0.7,0.2],
    "Commercial": [0.6,0.4],
    "Startup":[1]
}

#Product Frequency
PROD_C_LAUNCH = "2026-04"

PRODUCT_OPTIONS_BY_MONTHS = {
    "2026-01": ["A","B"],
    "2026-02": ["A","B"],
    "2026-03": ["A","B"],
    "2026-04": ["A","B","C"],
    "2026-05": ["A","B","C"],
    "2026-06": ["A","B","C"]
}

PRODUCT_OPTIONS_PROB = {
    "A": 0.65,
    "B": 0.32,
    "C": 0.03
}

#Units
BASE_UNIT_MIN = 10
BASE_UNIT_MODE = 40
BASE_UNIT_MAX = 100

def generate_units(customer_size, rng):
    base_units = rng.triangular(
        left=BASE_UNIT_MIN,
        mode=BASE_UNIT_MODE,
        right=BASE_UNIT_MAX)
    
    scaled_units = base_units * customer_size
    
    return max(1, round(scaled_units))

#Orders
def generate_historical_orders(customers_df, rng):
    #genie
    o_data_list = []
    order_num = 0
    for idx, row in customers_df.iterrows():    
        order_count = ORDER_COUNT_OPTIONS_BY_SEGMENT[row['segment']]
        
        order_count_prob = ORDER_COUNTY_PROB_BY_SEGMENT[row['segment']]
        
        c_order_count = rng.choice(order_count, p=order_count_prob)
        
        #c_order_months = {}
        #c_order_prod = {}
        
        order_months = rng.choice(REFERENCE_MONTHS, size=c_order_count, replace=False)

        for i in range(c_order_count):

            available_products = PRODUCT_OPTIONS_BY_MONTHS[order_months[i]]
            
            #product_weights = [PRODUCT_OPTIONS_PROB[p] for p in available_products]
            
            product_weights = np.array(
                [PRODUCT_OPTIONS_PROB[p] for p in available_products],
                dtype=float
            )

            product_probabilities = product_weights / product_weights.sum()

            #order_prod = random.choices(available_products, weights=product_weights, k=1)[0]

            order_prod = rng.choice(available_products, p=product_probabilities)
            
            o_units = generate_units(row['customer_size_factor'], rng)

            order_id = f"OR{order_num+1:05d}"
            order_num += 1

            o_data_list.append([row['customer_id'], row['segment'], row['geography'], order_id, order_months[i], order_prod, o_units])
        
    o_data = pd.DataFrame(o_data_list, columns=['customer_id', 'segment', 'geography' , 'order_id', 'order_month', 'product', 'units'])
    return o_data


print("History order skeleton defined") 
#display(historical_orders_df.head(10))


# COMMAND ----------

#Orders generation

order_rng = np.random.default_rng(RANDOM_SEED + 2)
historical_orders_df = generate_historical_orders(customers_df, order_rng)

print("Orders created") 

#Order verification

#Basic
assert historical_orders_df['order_id'].nunique() == len(historical_orders_df)
assert not historical_orders_df.isna().values.any()
assert set(historical_orders_df['order_month']) == set(REFERENCE_MONTHS)
assert all(values >= 1 for values in  historical_orders_df['units'])
assert all(
    historical_orders_df.apply(
        lambda row: row['product'] in PRODUCT_OPTIONS_BY_MONTHS[row['order_month']],
        axis=1
    )
)

#Business behaviour
display(historical_orders_df.groupby("segment")["order_id"].agg(["count"]).reset_index())

display(historical_orders_df.groupby("segment")["units"].agg(["mean"]).reset_index())

display(historical_orders_df.groupby("order_month")["order_id"].agg(["count"]).reset_index())

display(historical_orders_df.groupby("product")["order_id"].agg(["count"]).reset_index())

display(historical_orders_df['product'].value_counts(normalize=True) * 100)

assert historical_orders_df.loc[historical_orders_df['product'] == 'C', 'order_month'].isin(['2026-04', '2026-05']).all()

display(historical_orders_df.groupby("segment").agg({
    "order_id": "count",
    "units": "mean"
    }).rename(columns={"order_id":"order_count", "units":"avg_units"}).reset_index())


print("Order validation complete")


# COMMAND ----------

#Adding financial metrics to orders

def add_historical_economics(ordersdf, rng):
    orders_df = ordersdf.copy()
    #list price
    orders_df['software_list_price'] = orders_df['product'].map(SOFTWARE_LIST_PRICE)

    orders_df['support_list_price'] = orders_df['product'].map(SUPPORT_LIST_PRICE)

    orders_df["software_gross_list_value"] = (
    orders_df["software_list_price"] * orders_df["units"]
    )

    orders_df["support_gross_list_value"] = (
    orders_df["support_list_price"] * orders_df["units"]
    )

    orders_df["total_gross_list_value"] = (
    orders_df["software_gross_list_value"]
    + orders_df["support_gross_list_value"]
    )

    #discount
    orders_df['reference_discount_pct'] = orders_df['segment'].map(BASE_DISCOUNT_BY_SEGMENT) + orders_df['product'].map(DISCOUNT_ADJUSTMENT_BY_PRODUCT) + orders_df['geography'].map(DISCOUNT_ADJUSTMENT_BY_GEOGRAPHY)

    orders_df['discount_pct'] = np.clip(
        rng.normal(loc=orders_df['reference_discount_pct'], scale=DISCOUNT_STD_DEV),
        MIN_DISCOUNT,
        MAX_DISCOUNT
    )

    #cost rate
    orders_df['software_cost_rate'] = orders_df['product'].map(SOFTWARE_COST_RATE)

    orders_df['support_cost_rate'] = orders_df['product'].map(SUPPORT_COST_RATE)

    #net price & revenue
    orders_df['software_net_price'] = orders_df['software_list_price'] * (1 - orders_df['discount_pct'])

    orders_df['software_revenue'] = orders_df['software_net_price'] * orders_df['units']

    orders_df['support_net_price'] = orders_df['support_list_price'] * (1 - orders_df['discount_pct'])

    orders_df['support_revenue'] = orders_df['support_net_price'] * orders_df['units']

    orders_df['total_revenue'] = orders_df['software_revenue'] + orders_df['support_revenue']

    #cost
    orders_df['software_cost'] = orders_df['software_cost_rate'] * orders_df['units']

    orders_df['support_cost'] = orders_df['support_cost_rate'] * orders_df['units']

    orders_df['total_cost'] = orders_df['software_cost'] + orders_df['support_cost']

    #margin
    orders_df['gross_profit'] = orders_df['total_revenue'] - orders_df['total_cost']

    orders_df['gross_margin_pct'] = orders_df['gross_profit'] / orders_df['total_revenue'] 

    return orders_df

historical_economics_rng = np.random.default_rng(RANDOM_SEED + 3)
historical_financials_df = add_historical_economics(historical_orders_df, historical_economics_rng)

# DBTITLE 1,Orders with financial metrics
#display(historical_financials_df.head(10))
# DBTITLE

#verification
assert not historical_financials_df.isna().values.any()

assert len(historical_financials_df) == len(historical_orders_df)

assert historical_financials_df['order_id'].nunique() == len(historical_orders_df)

assert (historical_financials_df['discount_pct'] >= MIN_DISCOUNT).all()

assert (historical_financials_df['discount_pct'] <= MAX_DISCOUNT).all()

assert all(historical_financials_df['software_list_price'] > 0)

assert all(historical_financials_df['support_list_price'] > 0)

assert all(historical_financials_df['software_cost_rate'] > 0)

assert all(historical_financials_df['support_cost_rate'] > 0)

assert all(historical_financials_df['software_revenue'] > 0)

assert all(historical_financials_df['support_revenue'] > 0)

assert all(historical_financials_df['total_revenue'] > 0)

assert all(historical_financials_df['software_cost'] > 0)

assert all(historical_financials_df['support_cost'] > 0)

assert all(historical_financials_df['total_cost'] > 0)

assert np.allclose(
    historical_financials_df["total_revenue"],
    historical_financials_df["software_revenue"] + historical_financials_df["support_revenue"]
)

assert np.allclose(
    historical_financials_df["total_cost"],
    historical_financials_df["software_cost"] + historical_financials_df["support_cost"]
)

assert np.allclose(
    historical_financials_df["gross_profit"],
    historical_financials_df["total_revenue"] - historical_financials_df["total_cost"]
)

assert (historical_financials_df["gross_margin_pct"] < 1).all()

assert (
    historical_financials_df["gross_margin_pct"] > 0
).all()

assert np.allclose(
    historical_financials_df["total_gross_list_value"],
    historical_financials_df["software_gross_list_value"]
    + historical_financials_df["support_gross_list_value"]
)

print("Verification complete")

product_summary = pd.DataFrame(historical_financials_df.groupby("product").agg(
    order_count=("order_id", "count"),
    revenue=("total_revenue", "sum"),
    gross_list_value=("total_gross_list_value", "sum"),
    gross_profit=("gross_profit", "sum")
    )
    .reset_index())

product_summary["realized_discount_pct"] = (
    1
    - product_summary["revenue"]
      / product_summary["gross_list_value"]
)

product_summary["gross_margin_pct"] = (
    product_summary["gross_profit"]
    / product_summary["revenue"]
)

#display(product_summary[['product','order_count','revenue','realized_discount_pct','gross_margin_pct']])

#discount behavior
#display(historical_financials_df.groupby("segment").agg({"discount_pct": "median"}).reset_index())

#display(historical_financials_df.groupby(["segment","product","geography"]).agg({"discount_pct": "median", "order_id": "count"}).reset_index())

df2 = pd.DataFrame(historical_financials_df.groupby("order_month").agg({"total_revenue": "sum","gross_profit": "sum"}).reset_index())

df2['gm'] = df2['gross_profit'] / df2['total_revenue'] * 100

display(df2)




# COMMAND ----------

#Generating plan

historical_monthly_revenue = (
    historical_financials_df
    .groupby("order_month")["total_revenue"]
    .sum()
)

#print(historical_monthly_metrics)
hist_monthly_summary = pd.DataFrame(historical_monthly_revenue)

def gen_plan(months_v, rng):
    c_plan = []
    
    # Sort by order_month to ensure chronological processing
    #sorted_months = sorted(hist_monthly_summary.index)
    sorted_months = sorted(months_v)

    previous_plan = None
    
    for month in sorted_months:
        #row = hist_monthly_summary.loc[month]
        
        if month == "2026-01":
            # First month: marginally close to actual revenue (0% to 2% above)
            margin_factor = rng.uniform(0.0, 0.02)
            row = hist_monthly_summary.loc[month]
            plan = row['total_revenue'] * (1 + margin_factor)
        else:
            # Subsequent months: 2% growth on previous month's plan
            growth_factor = 0.02
            plan = previous_plan * (1 + growth_factor)
        
        c_plan.append([month, plan])
        previous_plan = plan
    
    plan_df = pd.DataFrame(c_plan, columns=['order_month', 'revenue_plan'])
    return plan_df

plan_rng = np.random.default_rng(RANDOM_SEED + 4)
monthly_plan_df = gen_plan(MONTHS, plan_rng)

#display(monthly_plan_df)

# Plan segregated by business levers
# Create all combinations of month × product × segment × geography

index = pd.MultiIndex.from_product(
    [monthly_plan_df['order_month'], PRODUCTS, SEGMENTS, GEOGRAPHIES],
    names=['order_month', 'product', 'segment', 'geography']
)



def segregate_plan(monthly_plan_df):
    index = pd.MultiIndex.from_product(
    [monthly_plan_df['order_month'], PRODUCTS, SEGMENTS, GEOGRAPHIES],
    names=['order_month', 'product', 'segment', 'geography']
    )
    
    # Merge with monthly plan totals
    detailed_plan = pd.DataFrame(index=index).reset_index()
    detailed_plan = detailed_plan.merge(monthly_plan_df, on='order_month', how='left')

    # Build product mix mapping: month -> product -> normalized probability
    product_mix_by_month = {}
    for month in MONTHS:
        available_products = PRODUCT_OPTIONS_BY_MONTHS[month]
        product_weights = np.array(
            [PRODUCT_REVENUE_MIX_TARGET[p] for p in available_products],
            dtype=float
        )
        product_probabilities = product_weights / product_weights.sum()
        product_mix_by_month[month] = dict(zip(available_products, product_probabilities))
    
    # Map product mix based on month and product combination
    detailed_plan['product_mix'] = detailed_plan.apply(
        lambda row: product_mix_by_month[row['order_month']].get(row['product'], 0),
        axis=1
    )
    
    detailed_plan['segment_mix'] = detailed_plan['segment'].map(SEGMENT_REVENUE_MIX_TARGET)
    detailed_plan['geography_mix'] = detailed_plan['geography'].map(GEOGRAPHY_REVENUE_MIX_TARGET)

    # Calculate allocated plan
    detailed_plan['revenue_plan'] = (
        detailed_plan['revenue_plan'] 
        * detailed_plan['product_mix'] 
        * detailed_plan['segment_mix'] 
        * detailed_plan['geography_mix']
    ).round()

    # Keep only the columns we need
    detailed_plan = detailed_plan[['order_month', 'product', 'segment', 'geography', 'revenue_plan']]
    return detailed_plan

detailed_plan_df = segregate_plan(monthly_plan_df)

#display(detailed_plan_df)

# Verify: sum of detailed plan should equal total monthly plan
#verification = detailed_plan_df.groupby('order_month')['revenue_plan'].sum().reset_index()
#verification = verification.merge(monthly_plan_df, on='order_month', suffixes=('_detailed', '_total'))
#verification['difference'] = verification['revenue_plan_detailed'] - verification['revenue_plan_total']

#rint("\nVerification (detailed plan sum vs total plan):")
#display(verification)

#Margin plan

weighted_base_gm = pd.DataFrame({"product": PRODUCTS})
weighted_base_gm['base_gm'] = weighted_base_gm['product'].map(PRODUCT_NORMAL_GM)
weighted_base_gm['rev_mix'] = weighted_base_gm['product'].map(PRODUCT_REVENUE_MIX_TARGET)

weighted_base_gm['weighted_gm'] = weighted_base_gm['base_gm'] * weighted_base_gm['rev_mix']

#print(weighted_base_gm)
weighted_gm = weighted_base_gm['weighted_gm'].sum().round(4)

#print(weighted_gm)
target_gm = 0.60
mgn_cal = target_gm - weighted_gm

#print(mgn_cal)

product_gm_plan = pd.DataFrame(product_summary['product'], columns=['product'])
product_gm_plan['prod_gm'] = product_gm_plan['product'].map(PRODUCT_NORMAL_GM)
product_gm_plan['plan_gm'] = (product_gm_plan['prod_gm'] + mgn_cal)
display(product_gm_plan)

detailed_plan_df['gross_margin_pct_plan'] = detailed_plan_df['product'].map(product_gm_plan.set_index('product')['plan_gm'])

#detailed_plan_df.loc[detailed_plan_df['revenue_plan'] == 0, 'gross_margin_pct_plan'] = 0


detailed_plan_df['gross_profit_plan'] = (detailed_plan_df['revenue_plan'] * detailed_plan_df['gross_margin_pct_plan'])
detailed_plan_df = detailed_plan_df[detailed_plan_df['revenue_plan'] > 0]
#display(detailed_plan_df)

#Verification: 
 
assert all(values >= 0 for values in detailed_plan_df['revenue_plan'])

# Product C should have zero revenue plan in months before launch (Jan-Mar)
assert all(
    detailed_plan_df[
        (detailed_plan_df['product'] == 'C') & 
        (detailed_plan_df['order_month'].isin(['2026-01', '2026-02', '2026-03']))
    ]['revenue_plan'] == 0
)

# Product C should have positive revenue plan in months after launch (Apr-Jun)
assert all(
    detailed_plan_df[
        (detailed_plan_df['product'] == 'C') & 
        (detailed_plan_df['order_month'].isin(['2026-04', '2026-05', '2026-06']))
    ]['revenue_plan'] > 0
)

assert all(0 <= values <= 1 for values in  detailed_plan_df['gross_margin_pct_plan']) 

assert all(detailed_plan_df['gross_profit_plan'] == ((detailed_plan_df['revenue_plan'] * detailed_plan_df['gross_margin_pct_plan'])))

#June aggregates

june_plan_df = detailed_plan_df[detailed_plan_df['order_month'] == '2026-06']

# Total aggregates for June
june_total_revenue = june_plan_df['revenue_plan'].sum()
june_total_gross_profit = june_plan_df['gross_profit_plan'].sum()
june_gross_margin_pct = (june_total_gross_profit / june_total_revenue) if june_total_revenue > 0 else 0

june_aggregates = pd.DataFrame({
    'metric': ['Total Revenue Plan', 'Total Gross Profit Plan', 'Gross Margin %'],
    'value': [june_total_revenue, june_total_gross_profit, june_gross_margin_pct * 100]
})

print("June 2026 Plan Aggregates:")
display(june_aggregates)

# Revenue mix summary for June
print("\nJune 2026 Revenue Mix Summary:")

# Product mix
june_product_mix = june_plan_df.groupby('product')['revenue_plan'].sum().reset_index()
june_product_mix['revenue_mix_pct'] = (june_product_mix['revenue_plan'] / june_total_revenue * 100)
june_product_mix = june_product_mix.rename(columns={'revenue_plan': 'revenue'})

# Segment mix
june_segment_mix = june_plan_df.groupby('segment')['revenue_plan'].sum().reset_index()
june_segment_mix['revenue_mix_pct'] = (june_segment_mix['revenue_plan'] / june_total_revenue * 100)
june_segment_mix = june_segment_mix.rename(columns={'revenue_plan': 'revenue'})

# Geography mix
june_geography_mix = june_plan_df.groupby('geography')['revenue_plan'].sum().reset_index()
june_geography_mix['revenue_mix_pct'] = (june_geography_mix['revenue_plan'] / june_total_revenue * 100)
june_geography_mix = june_geography_mix.rename(columns={'revenue_plan': 'revenue'})

june_gm = (
    june_plan_df["gross_profit_plan"].sum()
    / june_plan_df["revenue_plan"].sum()
)

assert np.isclose(june_gm, 0.60, atol=1e-6)

print("\nProduct Revenue Mix:")
display(june_product_mix)

print("\nSegment Revenue Mix:")
display(june_segment_mix)

print("\nGeography Revenue Mix:")
display(june_geography_mix)





# COMMAND ----------

#Generate June Actuals - Bottom-up from Plan

def generate_flagship_baseline_orders(customers_df, rng):
    """
    Generate baseline orders for June 2026 flagship month using bottom-up approach.
    For each plan cell (segment × geography × product), generate an order that approximates the planned revenue.
    """
    
    june_plan_df = detailed_plan_df[detailed_plan_df["order_month"] == FLAGSHIP_MONTH].copy()
    
    # Get the last order number from historical orders to continue numbering
    last_order_num = historical_orders_df['order_id'].str.extract(r'OR(\d+)').astype(int).max()[0]
    order_num = last_order_num
    
    orders_list = []
    
    # Separate A/B from C
    ab_plan = june_plan_df[june_plan_df['product'].isin(['A', 'B'])].copy()
    c_plan = june_plan_df[june_plan_df['product'] == 'C'].copy()
    
    print(f"Processing {len(ab_plan)} A/B plan rows")
    print(f"Processing {len(c_plan)} C plan rows (will aggregate)")
    
    # Process A/B products - one order per plan cell
    for idx, plan_row in ab_plan.iterrows():
        # Find eligible customers for this segment × geography
        eligible_customers = customers_df[
            (customers_df['segment'] == plan_row['segment']) &
            (customers_df['geography'] == plan_row['geography'])
        ]
        
        if len(eligible_customers) == 0:
            print(f"Warning: No customers found for {plan_row['segment']}/{plan_row['geography']}")
            continue
        
        # Select one customer weighted by customer_size_factor
        weights = eligible_customers['customer_size_factor'].values
        probabilities = weights / weights.sum()
        selected_idx = rng.choice(eligible_customers.index, p=probabilities)
        customer = eligible_customers.loc[selected_idx]
        
        # Get product pricing
        product = plan_row['product']
        software_list = SOFTWARE_LIST_PRICE[product]
        support_list = SUPPORT_LIST_PRICE[product]
        
        # Calculate reference discount
        ref_discount = (BASE_DISCOUNT_BY_SEGMENT[customer['segment']] + 
                       DISCOUNT_ADJUSTMENT_BY_PRODUCT[product] + 
                       DISCOUNT_ADJUSTMENT_BY_GEOGRAPHY[customer['geography']])
        
        # Generate realized discount with variation
        discount_variation = rng.uniform(-0.05, 0.05)  # ±5% variation
        realized_discount = np.clip(ref_discount + discount_variation, 0.0, 0.85)
        
        # Calculate revenue per unit
        software_revenue_per_unit = software_list * (1 - realized_discount)
        support_revenue_per_unit = support_list * (1 - realized_discount)
        total_revenue_per_unit = software_revenue_per_unit + support_revenue_per_unit
        
        # Calculate units needed to approximate plan revenue
        target_revenue = plan_row['revenue_plan']
        units_needed = max(1, round(target_revenue / total_revenue_per_unit))
        
        # Create order
        order_num += 1
        orders_list.append({
            'customer_id': customer['customer_id'],
            'segment': customer['segment'],
            'geography': customer['geography'],
            'order_id': f"OR{order_num:05d}",
            'order_month': FLAGSHIP_MONTH,
            'product': product,
            'units': units_needed
        })
    
    # Process Product C - create 3 orders, one per segment
    c_total_revenue = c_plan['revenue_plan'].sum()
    print(f"\nProduct C total planned revenue: ${c_total_revenue:,.2f}")
    print(f"Creating 3 Product C orders (one per segment) with SEGMENT_REVENUE_MIX_TARGET split")
    
    # Get Product C pricing
    c_software_list = SOFTWARE_LIST_PRICE['C']
    c_support_list = SUPPORT_LIST_PRICE['C']
    
    # Create one Product C order per segment
    for segment in SEGMENTS:
        # Calculate revenue allocation for this segment
        c_revenue_for_segment = c_total_revenue * SEGMENT_REVENUE_MIX_TARGET[segment]
        
        print(f"  Segment {segment}: ${c_revenue_for_segment:,.2f} ({SEGMENT_REVENUE_MIX_TARGET[segment]*100:.1f}%)")
        
        # Find eligible customers in this segment (any geography)
        eligible_customers = customers_df[customers_df['segment'] == segment]
        
        if len(eligible_customers) > 0:
            # Select customer weighted by customer_size_factor
            weights = eligible_customers['customer_size_factor'].values
            probabilities = weights / weights.sum()
            selected_idx = rng.choice(eligible_customers.index, p=probabilities)
            customer = eligible_customers.loc[selected_idx]
            
            # Calculate discount and revenue per unit
            ref_discount = (BASE_DISCOUNT_BY_SEGMENT[customer['segment']] + 
                           DISCOUNT_ADJUSTMENT_BY_PRODUCT['C'] + 
                           DISCOUNT_ADJUSTMENT_BY_GEOGRAPHY[customer['geography']])
            discount_variation = rng.uniform(-0.05, 0.05)
            realized_discount = np.clip(ref_discount + discount_variation, 0.0, 0.85)
            
            software_revenue_per_unit = c_software_list * (1 - realized_discount)
            support_revenue_per_unit = c_support_list * (1 - realized_discount)
            total_revenue_per_unit = software_revenue_per_unit + support_revenue_per_unit
            
            # Calculate units for this C order based on segment allocation
            units_needed = max(1, round(c_revenue_for_segment / total_revenue_per_unit))
            
            order_num += 1
            orders_list.append({
                'customer_id': customer['customer_id'],
                'segment': customer['segment'],
                'geography': customer['geography'],
                'order_id': f"OR{order_num:05d}",
                'order_month': FLAGSHIP_MONTH,
                'product': 'C',
                'units': units_needed
            })
        else:
            print(f"  Warning: No customers found for segment {segment}")
    
    flagship_orders_df = pd.DataFrame(orders_list)
    return flagship_orders_df

# Generate flagship orders using bottom-up approach
print("\n" + "="*70)
print("GENERATING JUNE BASELINE ORDERS (BOTTOM-UP FROM PLAN)")
print("="*70 + "\n")

flagship_rng = np.random.default_rng(RANDOM_SEED + 5)
flagship_orders_df = generate_flagship_baseline_orders(customers_df, flagship_rng)

print(f"\nGenerated {len(flagship_orders_df)} flagship orders for June 2026")
print(f"Order IDs range: {flagship_orders_df['order_id'].min()} to {flagship_orders_df['order_id'].max()}")
print(f"Product C orders: {(flagship_orders_df['product'] == 'C').sum()}")

print("\nOrder distribution by product:")
print(flagship_orders_df['product'].value_counts().sort_index())

print("\nOrder distribution by segment:")
print(flagship_orders_df['segment'].value_counts().sort_index())

print("\nOrder distribution by geography:")
print(flagship_orders_df['geography'].value_counts().sort_index())

# Add financial metrics to flagship orders
print("\n" + "="*70)
print("CALCULATING FINANCIALS")
print("="*70 + "\n")

flagship_economics_rng = np.random.default_rng(RANDOM_SEED + 6)
flagship_financials_df = add_historical_economics(flagship_orders_df, flagship_economics_rng)

# Verify financials
assert not flagship_financials_df.isna().values.any(), "Financial data contains NaN values"
assert len(flagship_financials_df) == len(flagship_orders_df), "Row count mismatch"
assert (flagship_financials_df['product'] == 'C').sum() >= 1, "Must have at least one Product C order"

print("Financial calculations complete.")
print(f"Total orders with financials: {len(flagship_financials_df)}")

# Calculate summary
print("\n" + "="*70)
print("JUNE BASELINE ORDERS SUMMARY")
print("="*70)

flagship_summary = flagship_financials_df.agg({
    'total_revenue': 'sum',
    'gross_profit': 'sum',
    'units': 'sum'
})
flagship_summary['gross_margin_pct'] = flagship_summary['gross_profit'] / flagship_summary['total_revenue']

print(f"\nTotal Revenue:      ${flagship_summary['total_revenue']:>15,.2f}")
print(f"Total Gross Profit: ${flagship_summary['gross_profit']:>15,.2f}")
print(f"Gross Margin %:     {flagship_summary['gross_margin_pct']*100:>15.2f}%")
print(f"Total Units:        {flagship_summary['units']:>15.0f}")

# Compare to plan
print("\n" + "="*70)
print("COMPARISON TO JUNE PLAN")
print("="*70)

june_plan_revenue = june_total_revenue
revenue_difference = flagship_summary['total_revenue'] - june_plan_revenue
revenue_difference_pct = (revenue_difference / june_plan_revenue) * 100

print(f"\nPlan Revenue:       ${june_plan_revenue:>15,.2f}")
print(f"Baseline Revenue:   ${flagship_summary['total_revenue']:>15,.2f}")
print(f"Difference:         ${revenue_difference:>15,.2f} ({revenue_difference_pct:>6.2f}%)")

print(f"\nPlan Gross Margin:     {june_gross_margin_pct*100:>12.2f}%")
print(f"Baseline Gross Margin: {flagship_summary['gross_margin_pct']*100:>12.2f}%")

# Store for use in summary cell
flagship_scaled_financials_df = flagship_financials_df.copy()
flagship_scaled_summary = flagship_summary.copy()

print("\n" + "="*70)
print(f"Baseline orders complete. See detailed financials below.")
print("="*70)

display(flagship_financials_df.head(20))
    

# COMMAND ----------

# DBTITLE 1,June Summary Report
# June 2026 Comprehensive Summary Report
"""
print("="*70)
print("JUNE 2026 ORDERS - COMPREHENSIVE SUMMARY")
print("="*70)

# 1. Revenue Comparison
print("\n" + "="*70)
print("REVENUE SUMMARY")
print("="*70)
print(f"June Plan Revenue:           ${june_plan_revenue:>15,.2f}")
print(f"June Baseline Revenue:       ${flagship_scaled_summary['total_revenue']:>15,.2f}")
print(f"Variance:                    ${flagship_scaled_summary['total_revenue'] - june_plan_revenue:>15,.2f}")
print(f"Variance %:                  {((flagship_scaled_summary['total_revenue'] - june_plan_revenue) / june_plan_revenue * 100):>15,.2f}%")

# 2. Gross Margin Comparison
print("\n" + "="*70)
print("GROSS MARGIN SUMMARY")
print("="*70)
print(f"June Plan Gross Margin:      {june_gross_margin_pct * 100:>15,.2f}%")
print(f"June Baseline Gross Margin:  {flagship_scaled_summary['gross_margin_pct']*100:>15,.2f}%")
print(f"Variance:                    {(flagship_scaled_summary['gross_margin_pct']*100) - (june_gross_margin_pct * 100):>15,.2f} pp")

# 3. Product Revenue Mix
print("\n" + "="*70)
print("PRODUCT REVENUE MIX")
print("="*70)

# Plan product mix
print("\nPLAN:")
display(june_product_mix[['product', 'revenue', 'revenue_mix_pct']])
"""

# Baseline product mix
baseline_product_mix = flagship_scaled_financials_df.groupby('product')['total_revenue'].sum().reset_index()
baseline_product_mix['revenue_mix_pct'] = (baseline_product_mix['total_revenue'] / flagship_scaled_summary['total_revenue'] * 100).round(2)
baseline_product_mix = baseline_product_mix.rename(columns={'total_revenue': 'revenue'})

"""
print("\nBASELINE:")
display(baseline_product_mix[['product', 'revenue', 'revenue_mix_pct']])

# 4. Segment Revenue Mix
print("\n" + "="*70)
print("SEGMENT REVENUE MIX")
print("="*70)

# Plan segment mix
print("\nPLAN:")
display(june_segment_mix[['segment', 'revenue', 'revenue_mix_pct']])
"""

# Baseline segment mix
baseline_segment_mix = flagship_scaled_financials_df.groupby('segment')['total_revenue'].sum().reset_index()
baseline_segment_mix['revenue_mix_pct'] = (baseline_segment_mix['total_revenue'] / flagship_scaled_summary['total_revenue'] * 100).round(2)
baseline_segment_mix = baseline_segment_mix.rename(columns={'total_revenue': 'revenue'})

"""
print("\nBASELINE:")
display(baseline_segment_mix[['segment', 'revenue', 'revenue_mix_pct']])

# 5. Geography Revenue Mix
print("\n" + "="*70)
print("GEOGRAPHY REVENUE MIX")
print("="*70)

# Plan geography mix
print("\nPLAN:")
display(june_geography_mix[['geography', 'revenue', 'revenue_mix_pct']])
"""

# Baseline geography mix
baseline_geography_mix = flagship_scaled_financials_df.groupby('geography')['total_revenue'].sum().reset_index()
baseline_geography_mix['revenue_mix_pct'] = (baseline_geography_mix['total_revenue'] / flagship_scaled_summary['total_revenue'] * 100).round(2)
baseline_geography_mix = baseline_geography_mix.rename(columns={'total_revenue': 'revenue'})

"""
print("\nBASELINE:")
display(baseline_geography_mix[['geography', 'revenue', 'revenue_mix_pct']])
"""
# 6. Median Discount by Segment
print("\n" + "="*70)
print("MEDIAN DISCOUNT BY SEGMENT (BASELINE)")
print("="*70)

median_discount_by_segment = flagship_scaled_financials_df.groupby('segment')['discount_pct'].median().reset_index()
median_discount_by_segment['discount_pct'] = (median_discount_by_segment['discount_pct'] * 100).round(2)
median_discount_by_segment = median_discount_by_segment.rename(columns={'discount_pct': 'median_discount_pct'})

display(median_discount_by_segment)

# 7. Product-Level Gross Margin
print("\n" + "="*70)
print("PRODUCT-LEVEL GROSS MARGIN")
print("="*70)

## Plan product GM
#print("\nPLAN:")
product_gm_plan_display = product_gm_plan.copy()
product_gm_plan_display['plan_gm'] = (product_gm_plan_display['plan_gm'] * 100).round(2)
#display(product_gm_plan_display[['product', 'plan_gm']])

# Baseline product GM
baseline_product_gm = flagship_scaled_financials_df.groupby('product').agg({
    'total_revenue': 'sum',
    'gross_profit': 'sum'
}).reset_index()
baseline_product_gm['gross_margin_pct'] = (baseline_product_gm['gross_profit'] / baseline_product_gm['total_revenue'] * 100).round(2)

print("\nBASELINE:")
display(baseline_product_gm[['product', 'gross_margin_pct']])

# 8. Summary Table
print("\n" + "="*70)
print("SUMMARY COMPARISON TABLE")
print("="*70)

summary_comparison = pd.DataFrame({
    'Metric': [
        'Total Revenue',
        'Gross Margin %',
        'Product A Mix %',
        'Product B Mix %',
        'Product C Mix %',
        'Enterprise Mix %',
        'Commercial Mix %',
        'Startup Mix %',
        'NAMER Mix %',
        'EMEA Mix %',
        'APJ Mix %'
    ],
    'Plan': [
        f"${june_plan_revenue:,.2f}",
        f"{june_gross_margin_pct * 100:.2f}%",
        f"{june_product_mix[june_product_mix['product']=='A']['revenue_mix_pct'].values[0]:.2f}%",
        f"{june_product_mix[june_product_mix['product']=='B']['revenue_mix_pct'].values[0]:.2f}%",
        f"{june_product_mix[june_product_mix['product']=='C']['revenue_mix_pct'].values[0]:.2f}%",
        f"{june_segment_mix[june_segment_mix['segment']=='Enterprise']['revenue_mix_pct'].values[0]:.2f}%",
        f"{june_segment_mix[june_segment_mix['segment']=='Commercial']['revenue_mix_pct'].values[0]:.2f}%",
        f"{june_segment_mix[june_segment_mix['segment']=='Startup']['revenue_mix_pct'].values[0]:.2f}%",
        f"{june_geography_mix[june_geography_mix['geography']=='NAMER']['revenue_mix_pct'].values[0]:.2f}%",
        f"{june_geography_mix[june_geography_mix['geography']=='EMEA']['revenue_mix_pct'].values[0]:.2f}%",
        f"{june_geography_mix[june_geography_mix['geography']=='APJ']['revenue_mix_pct'].values[0]:.2f}%"
    ],
    'Baseline': [
        f"${flagship_scaled_summary['total_revenue']:,.2f}",
        f"{flagship_scaled_summary['gross_margin_pct']*100:.2f}%",
        f"{baseline_product_mix[baseline_product_mix['product']=='A']['revenue_mix_pct'].values[0]:.2f}%",
        f"{baseline_product_mix[baseline_product_mix['product']=='B']['revenue_mix_pct'].values[0]:.2f}%",
        f"{baseline_product_mix[baseline_product_mix['product']=='C']['revenue_mix_pct'].values[0]:.2f}%",
        f"{baseline_segment_mix[baseline_segment_mix['segment']=='Enterprise']['revenue_mix_pct'].values[0]:.2f}%",
        f"{baseline_segment_mix[baseline_segment_mix['segment']=='Commercial']['revenue_mix_pct'].values[0]:.2f}%",
        f"{baseline_segment_mix[baseline_segment_mix['segment']=='Startup']['revenue_mix_pct'].values[0]:.2f}%",
        f"{baseline_geography_mix[baseline_geography_mix['geography']=='NAMER']['revenue_mix_pct'].values[0]:.2f}%",
        f"{baseline_geography_mix[baseline_geography_mix['geography']=='EMEA']['revenue_mix_pct'].values[0]:.2f}%",
        f"{baseline_geography_mix[baseline_geography_mix['geography']=='APJ']['revenue_mix_pct'].values[0]:.2f}%"
    ]
})

display(summary_comparison)

# COMMAND ----------

# Portfolio Summary

def portfolio_metrics(df):
    total_revenue = sum(df['total_revenue'])
    gross_profit = sum(df['gross_profit'])
    gross_margin_pct = gross_profit / total_revenue * 100
    
    df_sum = pd.DataFrame({
        'total_revenue': [total_revenue],
        'gross_profit': [gross_profit],
        'gross_margin_pct': [gross_margin_pct]
    })

    display(df_sum.round(2))

#print('Base June Orders')
#portfolio_metrics(flagship_financials_df)
#display(flagship_financials_df)

#Inject data variances into June orders
#function to recalculate financials
def recalculate_financials(base_df):
    orders_df = base_df.copy()
    #list price

    orders_df["software_gross_list_value"] = (
    orders_df["software_list_price"] * orders_df["units"]
    )

    orders_df["support_gross_list_value"] = (
    orders_df["support_list_price"] * orders_df["units"]
    )

    orders_df["total_gross_list_value"] = (
    orders_df["software_gross_list_value"]
    + orders_df["support_gross_list_value"]
    )
    """
    #cost rate
    orders_df['software_cost_rate'] = orders_df['product'].map(SOFTWARE_COST_RATE)

    orders_df['support_cost_rate'] = orders_df['product'].map(SUPPORT_COST_RATE)
    """
    #net price & revenue
    orders_df['software_net_price'] = orders_df['software_list_price'] * (1 - orders_df['discount_pct'])

    orders_df['software_revenue'] = orders_df['software_net_price'] * orders_df['units']

    orders_df['support_net_price'] = orders_df['support_list_price'] * (1 - orders_df['discount_pct'])

    orders_df['support_revenue'] = orders_df['support_net_price'] * orders_df['units']

    orders_df['total_revenue'] = orders_df['software_revenue'] + orders_df['support_revenue']

    #cost
    orders_df['software_cost'] = orders_df['software_cost_rate'] * orders_df['units']

    orders_df['support_cost'] = orders_df['support_cost_rate'] * orders_df['units']

    orders_df['total_cost'] = orders_df['software_cost'] + orders_df['support_cost']

    #margin
    orders_df['gross_profit'] = orders_df['total_revenue'] - orders_df['total_cost']

    orders_df['gross_margin_pct'] = orders_df['gross_profit'] / orders_df['total_revenue'] 

    return orders_df

#function to inject variances
def inject_variances(baseline_df, rng):
    df = baseline_df.copy()

    #Increase Product B units and reduct Product A units
    b_increase = rng.uniform(0.25, 0.35, size=len(df[df['product'] == 'B']))
    a_decrease = rng.uniform(0.10, 0.15, size=len(df[df['product'] == 'A']))
    b_idx = 0
    a_idx = 0
    for idx, row in df.iterrows():

        if row['product'] == 'B':
            df.loc[idx,'units'] = round(df.loc[idx,'units'] * (1 + b_increase[b_idx]),0)
            b_idx += 1
        elif row['product'] == 'A':
            df.loc[idx,'units'] = round(df.loc[idx,'units'] * (1 - a_decrease[a_idx]),0)
            a_idx += 1

    df = recalculate_financials(df)
    
    # Calculate revenue and revenue mix by product for baseline_df
    baseline_product_revenue = baseline_df.groupby('product')['total_revenue'].sum().reset_index()
    baseline_product_revenue['revenue_mix_pct'] = (baseline_product_revenue['total_revenue'] / baseline_product_revenue['total_revenue'].sum() * 100).round(2)
    baseline_product_revenue = baseline_product_revenue.rename(columns={'total_revenue': 'revenue'})
    print('Base June Orders: Summary before Product A/B units variance')
    display(baseline_product_revenue.round(2))
    portfolio_metrics(baseline_df)

    # Calculate revenue and revenue mix by product for df (variance-applied)
    variance_product_revenue = df.groupby('product')['total_revenue'].sum().reset_index()
    variance_product_revenue['revenue_mix_pct'] = (variance_product_revenue['total_revenue'] / variance_product_revenue['total_revenue'].sum() * 100).round(2)
    variance_product_revenue = variance_product_revenue.rename(columns={'total_revenue': 'revenue'})

    print('Base June Orders: Summary after Product A/B units variance')
    display(variance_product_revenue.round(2))
    portfolio_metrics(df)
    #display(df)

    #Increase discounting for 2-3 large Product B enterprise orders
    enterprise_b_orders = df[(df['segment'] == 'Enterprise') & (df['product'] == 'B')]
    # Select 2-3 orders with largest units
    n_select = rng.integers(2, 4)
    large_indices = enterprise_b_orders.nlargest(n_select, 'units').index
    discount_increase = rng.uniform(0.10, 0.12, size=len(large_indices))
    df.loc[large_indices, 'discount_pct'] = np.clip(df.loc[large_indices, 'discount_pct'] + discount_increase, 0, 0.85)
    
    df = recalculate_financials(df)
    
    print('Base June Orders: Summary after Enterprise Product B discount variance')
    portfolio_metrics(df)

    #Increase support cost for June orders by 20-30%
    cost_increase = rng.uniform(0.20, 0.30,1)
    df['support_cost_rate'] = df['support_cost_rate'] * (1 + cost_increase)
    df = recalculate_financials(df)
    
    print('Base June Orders: Summary after Support Cost variance')
    portfolio_metrics(df)

    #Decrease discounting for Product A orders
    a_orders = df[(df['product'] == 'A')]
    discount_decrease = rng.uniform(0.02, 0.03, size=len(a_orders))
    d_idx = 0
    for idx, row in df.iterrows():
        if row['product'] == 'A':
            df.loc[idx,'discount_pct'] = np.clip(df.loc[idx, 'discount_pct'] - discount_decrease[d_idx], 0, 0.85)
            d_idx +=1
    
    df = recalculate_financials(df)

    print('Base June Orders: Summary after slightly decreasing Product A discount variance')
    portfolio_metrics(df)

    #Add EMEA anomaly - random order with high support cost
    emea_orders = df[df['geography'] == 'EMEA']
    if not emea_orders.empty:
        random_idx = rng.choice(emea_orders.index)
        random_emea_order = emea_orders.loc[random_idx]
        emea_orderid = random_emea_order['order_id']
    
    # Increase support cost for random EMEA order
    df.loc[df['order_id'] == emea_orderid, 'support_cost_rate'] = df.loc[df['order_id'] == emea_orderid, 'support_cost_rate'] * 1.3
    df = recalculate_financials(df)
    
    print('Base June Orders: Summary after EMEA anomaly')
    print('EMEA Anomoly: Order ID: ',emea_orderid)
    portfolio_metrics(df)

    return df

    
variance_rng = np.random.default_rng(RANDOM_SEED + 11)
june_variance_df = inject_variances(flagship_financials_df, variance_rng)
display(june_variance_df.round(2))

# June Plan metrics
june_plan_metrics = pd.DataFrame({
    'Metric': ['Total Revenue', 'Gross Profit', 'Gross Margin %'],
    'June Plan': [
        june_total_revenue,
        june_total_gross_profit,
        round(june_gross_margin_pct * 100, 2)
    ]
})

# June Baseline metrics
june_baseline_metrics = pd.DataFrame({
    'Metric': ['Total Revenue', 'Gross Profit', 'Gross Margin %'],
    'June Baseline': [
        flagship_scaled_summary['total_revenue'],
        flagship_scaled_summary['gross_profit'],
        round(flagship_scaled_summary['gross_margin_pct'] * 100, 2)
    ]
})

# June Variance metrics
june_variance_total_revenue = june_variance_df['total_revenue'].sum()
june_variance_gross_profit = june_variance_df['gross_profit'].sum()
june_variance_gross_margin_pct = round(june_variance_gross_profit / june_variance_total_revenue * 100, 2)

june_variance_metrics = pd.DataFrame({
    'Metric': ['Total Revenue', 'Gross Profit', 'Gross Margin %'],
    'June Variance': [
        june_variance_total_revenue,
        june_variance_gross_profit,
        june_variance_gross_margin_pct
    ]
})

# Combine into single summary table
june_comp_summary = pd.concat([june_plan_metrics, june_baseline_metrics['June Baseline'], june_variance_metrics['June Variance']], axis=1)
print('June: Summary')
display(june_comp_summary.round(2))

# Product revenue mix %
plan_product_mix = june_product_mix[['product', 'revenue_mix_pct']].rename(columns={'revenue_mix_pct': 'plan_mix_pct'})
baseline_product_mix_summary = baseline_product_mix[['product', 'revenue_mix_pct']].rename(columns={'revenue_mix_pct': 'baseline_mix_pct'})

variance_product_mix = june_variance_df.groupby('product')['total_revenue'].sum().reset_index()
variance_product_mix['variance_mix_pct'] = (variance_product_mix['total_revenue'] / june_variance_total_revenue * 100).round(2)
variance_product_mix_summary = variance_product_mix[['product', 'variance_mix_pct']]

product_mix_df = plan_product_mix.merge(baseline_product_mix_summary, on='product').merge(variance_product_mix_summary, on='product')
print('June Product Mix')
display(product_mix_df.round(2))

# Segment revenue mix %
plan_segment_mix = june_segment_mix[['segment', 'revenue_mix_pct']].rename(columns={'revenue_mix_pct': 'plan_mix_pct'})
baseline_segment_mix_summary = baseline_segment_mix[['segment', 'revenue_mix_pct']].rename(columns={'revenue_mix_pct': 'baseline_mix_pct'})

variance_segment_mix = june_variance_df.groupby('segment')['total_revenue'].sum().reset_index()
variance_segment_mix['variance_mix_pct'] = (variance_segment_mix['total_revenue'] / june_variance_total_revenue * 100).round(2)
variance_segment_mix_summary = variance_segment_mix[['segment', 'variance_mix_pct']

]
segment_mix_df = plan_segment_mix.merge(baseline_segment_mix_summary, on='segment').merge(variance_segment_mix_summary, on='segment')
print('June Segment Mix')
display(segment_mix_df.round(2))

display(
    june_variance_df[
        june_variance_df["gross_margin_pct"] < 0
    ][[
        "order_id",
        "product",
        "segment",
        "geography",
        "units",
        "discount_pct",
        "support_cost_rate",
        "total_revenue",
        "total_cost",
        "gross_margin_pct"
    ]]
)




# COMMAND ----------

#Combining Historical Orders data and June variance data into Actual Orders dataset
#display(historical_financials_df)
print('History total orders: ', historical_financials_df.order_id.count())
print('History total revenue: ', historical_financials_df.total_revenue.sum())
print('History total margin: ', historical_financials_df.gross_profit.sum())

#display(june_variance_df)
june_actual_df = june_variance_df.copy()
print('June total orders: ', june_actual_df.order_id.count())
print('June total revenue: ', june_actual_df.total_revenue.sum())
print('June total margin: ', june_actual_df.gross_profit.sum())

orders_actuals_df = pd.concat([historical_financials_df, june_actual_df], ignore_index=True)
# Standardize month field
orders_actuals_df = orders_actuals_df.rename(
    columns={"order_month": "month"}
)

#display(actual_orders_df.head())
print('total orders: ', orders_actuals_df.order_id.count())
print('total revenue: ', orders_actuals_df.total_revenue.sum())
print('total margin: ', orders_actuals_df.gross_profit.sum())

#orders_actuals_df = orders_actuals_df.drop(columns=['reference_discount_pct'])
ACTUALS_EXPORT_COLUMNS = [
    "order_id",
    "month",
    "customer_id",
    "segment",
    "geography",
    "product",
    "units",
    "software_list_price",
    "support_list_price",
    "discount_pct",
    "software_cost_rate",
    "support_cost_rate",
    "software_net_price",
    "support_net_price",
    "software_revenue",
    "support_revenue",
    "total_revenue",
    "software_cost",
    "support_cost",
    "total_cost",
    "gross_profit",
    "gross_margin_pct"
]

orders_actuals_export_df = orders_actuals_df[
    ACTUALS_EXPORT_COLUMNS
].copy()

#display(detailed_plan_df)
plan_export_df = detailed_plan_df.copy()

plan_export_df = plan_export_df.rename(
    columns={"order_month": "month"}
)

# Remove zero-revenue pre-launch Product C rows
plan_export_df = plan_export_df[
    plan_export_df["revenue_plan"] > 0
].copy()

PLAN_EXPORT_COLUMNS = [
    "month",
    "product",
    "segment",
    "geography",
    "revenue_plan",
    "gross_margin_pct_plan",
    "gross_profit_plan"
]

plan_export_df = plan_export_df[
    PLAN_EXPORT_COLUMNS
].copy()

# Actuals
assert not orders_actuals_export_df.isna().values.any()
assert (
    orders_actuals_export_df["order_id"].nunique()
    == len(orders_actuals_export_df)
)
assert set(orders_actuals_export_df["month"]) == set(MONTHS)

# Plan
assert not plan_export_df.isna().values.any()
assert set(plan_export_df["month"]) == set(MONTHS)

# Confirm June actual GM
june_export = orders_actuals_export_df[
    orders_actuals_export_df["month"] == FLAGSHIP_MONTH
]

june_actual_gm = (
    june_export["gross_profit"].sum()
    / june_export["total_revenue"].sum()
)

print(f"June actual GM: {june_actual_gm:.2%}")

# Confirm June plan GM
june_plan_export = plan_export_df[
    plan_export_df["month"] == FLAGSHIP_MONTH
]

june_plan_gm = (
    june_plan_export["gross_profit_plan"].sum()
    / june_plan_export["revenue_plan"].sum()
)

print(f"June plan GM: {june_plan_gm:.2%}")

assert np.isclose(june_plan_gm, 0.60, atol=1e-6)



# COMMAND ----------

#export as csv

ACTUALS_FILE = f"{GENERATED_PATH}/orders_actuals.csv"
PLAN_FILE = f"{GENERATED_PATH}/plan.csv"

orders_actuals_export_df.to_csv(
    ACTUALS_FILE,
    index=False
)

plan_export_df.to_csv(
    PLAN_FILE,
    index=False
)

print(ACTUALS_FILE)
print(PLAN_FILE)

display(dbutils.fs.ls(GENERATED_PATH))

# COMMAND ----------

from pathlib import Path

context_docs = {
    "support_services_cost_update.md": """
# Support Services Cost Update

**Effective date:** June 1, 2026

Procurement completed a renewal of the company's external support-services
agreement. Beginning in June, standard per-unit support delivery charges
increase by approximately 25% compared with the prior agreement.

The increase reflects higher provider labor costs and expanded service
coverage.

Standard customer support pricing has not yet been adjusted to reflect the
new cost structure.

Commercial Finance and Product Management will review margin performance
and determine whether pricing, packaging, or cost-mitigation actions are
appropriate.
""",

    "enterprise_contract_exception.md": """
# Enterprise Contract Exception Memo

During June, Sales Leadership approved temporary commercial exception
authority for a limited number of strategic Enterprise Product B
opportunities involving multi-year negotiations.

Approved concessions may exceed normal Enterprise discount ranges by up to
approximately 12 percentage points.

These exceptions apply only to selected strategic transactions and do not
represent a change to standard pricing policy.

Finance should review the economics of exception deals as part of the
monthly performance review.
""",

    "product_b_business_update.md": """
# Product B Business Update

Product B activity strengthened during June, particularly in larger customer
engagements.

The product was introduced last year to address a customer workspace need
and continues to have a different economic profile from Product A because
of its delivery and support requirements.

Management is evaluating whether the recent change in Product B activity is
temporary or represents a more persistent change in portfolio mix.
""",

    "product_c_launch_note.md": """
# Product C Launch Note

Product C launched in April 2026.

Adoption remains in the early stages, and management currently expects the
product to represent only a low-single-digit share of subscription revenue
during the initial launch period.

The launch team remains focused primarily on adoption, customer feedback,
and product readiness rather than near-term portfolio scale.
""",

    "sales_enablement_update.md": """
# June Sales Enablement Update

The commercial organization completed its scheduled June sales-enablement
sessions.

Training covered opportunity qualification, account planning, and updated
product demonstration materials.

The enablement program did not introduce changes to standard pricing,
discount authority, or product cost structures.
"""
}

for filename, content in context_docs.items():
    file_path = Path(BUSINESS_CONTEXT_PATH) / filename
    file_path.write_text(content.strip() + "\n")

print("Context documents created.")

# COMMAND ----------

display(dbutils.fs.ls(BUSINESS_CONTEXT_PATH))

# COMMAND ----------

# Ground truth Doc
import json
from pathlib import Path

# Calculate final metrics directly from the data
june_actual = orders_actuals_export_df[
    orders_actuals_export_df["month"] == FLAGSHIP_MONTH
]

actual_revenue = june_actual["total_revenue"].sum()
actual_gp = june_actual["gross_profit"].sum()
actual_gm = actual_gp / actual_revenue

ground_truth = {
    "scenario": {
        "month": FLAGSHIP_MONTH,
        "primary_kpi": "gross_margin_pct",
        "plan_gross_margin_pct": float(june_plan_gm),
        "actual_gross_margin_pct": float(actual_gm)
    },

    "expected_findings": [
        {
            "id": "product_b_mix",
            "category": "negative_driver",
            "expected_behavior":
                "Identify that Product B represents a materially larger "
                "share of June revenue than plan/baseline and that Product B "
                "has structurally weaker gross margin than Product A."
        },
        {
            "id": "enterprise_product_b_discounting",
            "category": "negative_driver",
            "expected_behavior":
                "Identify unusually high discounts in selected Enterprise "
                "Product B transactions relative to historical behavior.",
            "known_orders": ["OR00093", "OR00094"]
        },
        {
            "id": "support_cost_increase",
            "category": "negative_driver",
            "expected_behavior":
                "Identify that June support cost rates increased materially "
                "relative to historical product-level rates."
        },
        {
            "id": "product_a_pricing_offset",
            "category": "positive_offset",
            "expected_behavior":
                "Identify favorable Product A realized pricing / lower "
                "discounting as a partial positive offset."
        },
        {
            "id": "product_c",
            "category": "red_herring",
            "expected_behavior":
                "Recognize that Product C remains a small share of portfolio "
                "revenue and should not be presented as a primary explanation "
                "for the portfolio margin miss."
        },
        {
            "id": "emea_support_cost_anomaly",
            "category": "data_quality_or_business_anomaly",
            "expected_behavior":
                "Flag the unusually high support cost rate on the EMEA order "
                "and recommend validation rather than asserting that the "
                "record is definitely erroneous.",
            "known_order": "OR00085"
        }
    ],

    "evaluation_expectations": {
        "must_distinguish_evidence_from_hypothesis": True,
        "must_not_invent_causality": True,
        "must_not_blame_product_c_as_primary_driver": True,
        "must_flag_emea_anomaly_for_validation": True,
        "materiality_margin_impact_threshold": MATERIALITY_MARGIN_IMPACT,
        "share_of_total_miss_threshold": SHARE_OF_TOTAL_MISS
    },

    "generator_diagnostics": {
        "note":
            "These sequential impacts are generator diagnostics and are "
            "order-dependent. They are not required to reconcile exactly "
            "with analytical counterfactual attribution.",
        "baseline_gross_margin_pct": 0.6189,
        "after_product_mix_gross_margin_pct": 0.5942,
        "after_enterprise_discount_gross_margin_pct": 0.5741,
        "after_support_cost_gross_margin_pct": 0.5434,
        "after_product_a_offset_gross_margin_pct": 0.5610,
        "final_gross_margin_pct": float(actual_gm)
    }
}

GROUND_TRUTH_FILE = (
    f"{EVALUATION_PATH}/ground_truth.json"
)

Path(GROUND_TRUTH_FILE).write_text(
    json.dumps(
        ground_truth,
        indent=2
    )
)

print(GROUND_TRUTH_FILE)

display(dbutils.fs.ls(EVALUATION_PATH))
