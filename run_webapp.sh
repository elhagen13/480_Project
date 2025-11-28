#!/bin/bash
export OMP_NUM_THREADS=1
export KMP_DUPLICATE_LIB_OK=TRUE
export KMP_INIT_AT_FORK=FALSE

# Activate virtual environment
source venv/bin/activate

# NOTE: Run this once when setting up your environment:
# pip install -r requirements.txt

# Launch Streamlit app
streamlit run webapp.py
