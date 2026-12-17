# Databricks notebook source

import sys
import pandas as pd
import numpy as np

print("Python version:", sys.version)
print("pandas version:", pd.__version__)
print("NumPy version:", np.__version__)
print("Spark version:", spark.version)


# COMMAND ----------

products = pd.DataFrame(
    {
        "product": ["A", "B", "C"],
        "normal_margin": [0.70,0.45, 0.55],
        "normal_mix": [0.65, 0.32, 0.03]
    }
)

products


# COMMAND ----------

products["weighted_margin"] = (
    products["normal_margin"] * products["normal_mix"]  
)

products
