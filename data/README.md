# Data Directory

This directory contains generated customer data files.

## Files Generated

After running `python3 run_analysis.py`, you'll find:

- `customer_data.csv` - Original dataset with 10,000 customer records
- `customer_data_segmented.csv` - Dataset with customer segment labels

## Generate Data

To generate the data files:

```bash
python3 src/data_generator.py
```

Or run the complete pipeline:

```bash
python3 run_analysis.py
```
