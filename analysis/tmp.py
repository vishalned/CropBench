import glob
import os
import pandas as pd
import json



root_dir = "/home/vnedungadi/CropBench/outputs"

# list the dates in the root_dir
dates = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]

exp_names = [d for sub_dir in dates for d in os.listdir(os.path.join(root_dir, sub_dir))]



## full list of metric.json files

metric_files = glob.glob(os.path.join(root_dir, '**', 'metrics.json'), recursive=True)


## metric file is a json file with the following structure:
## {
##   "seed": int,
##   "dataset_target": str,
##   "model_target": str,
##   "pretrained_ckpt_path": str,
##   "task_type": str,
##   "trainer": str,
##   "metrics": dict
## }

## we want to collect all the results and put it into a pandas dataframe

df = pd.DataFrame()

for metric_file in metric_files:
    with open(metric_file, 'r') as f:
        data = json.load(f)
        df = pd.concat([df, pd.DataFrame([data])], ignore_index=True)

print(df)

## we clean the names a bit. 
## for dataset target, we only keep the last part of the string after the last dot
## we remove model_target, task_type, trainer from the dataframe
## for pretrained_ckpt_path, we rename it to pretrain_ckpt and only keep the third from last part of the string split by /
## also metrics is a dictionary, so we need to flatten it by using the keys as new columns

df_clean = df.copy()
df_clean['dataset_target'] = df_clean['dataset_target'].str.split('.').str[-1]
df_clean.drop(columns=['model_target', 'task_type', 'trainer'], inplace=True)
df_clean['pretrain_ckpt'] = df_clean['pretrained_ckpt_path'].str.split('/').str[-3]
df_clean.drop(columns=['pretrained_ckpt_path'], inplace=True)
df_clean = df_clean.join(pd.json_normalize(df_clean['metrics']))
df_clean.drop(columns=['metrics'], inplace=True)

print(df_clean)


## we group the data based on dataset_target and pretrained_ckpt, and compute the mean and std of the metrics (some metrics have nan)
## we also compute the number of runs for each group

df_grouped = df_clean.groupby(['dataset_target', 'pretrain_ckpt']).agg({
    'test_accuracy': ['mean', 'std'],
    'test_top3_accuracy': ['mean', 'std'],
    'test_mse': ['mean', 'std'],
    'test_rmse': ['mean', 'std'],
    'test_mae': ['mean', 'std'],
    'test_r2': ['mean', 'std'],
})

print(df_grouped)