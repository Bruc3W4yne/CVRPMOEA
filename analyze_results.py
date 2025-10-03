"""
Post-processing analysis script for MOVRP results
Computes all metrics from existing CSV files - NO RE-RUNNING NEEDED
"""
import pandas as pd
import numpy as np
import glob
import os
from collections import defaultdict

# Import metrics from your existing code
import sys
sys.path.append('.')
from src.eval.metrics import hypervolume_2d, igd_2d, coverage_C, dedupe_points


def load_summary_clean():
    """Load the summary_clean CSV with all runs"""
    if not os.path.exists("results/summary_clean.csv"):
        print("ERROR: results/summary_clean.csv not found!")
        return None
    
    df = pd.read_csv("results/summary_clean.csv")
    print(f"Loaded {len(df)} runs from summary_clean.csv")
    print(f"Algorithms: {df['Algorithm'].unique()}")
    print(f"Instances: {df['Instance'].unique()}")
    print(f"Parameter configurations: {df.groupby(['PopSize', 'Generations']).size().to_dict()}")
    return df


def load_pareto_fronts():
    """Load all Pareto front CSV files"""
    front_files = glob.glob("results/front_*.csv")
    print(f"\nFound {len(front_files)} front files")
    
    fronts = {}
    for file in front_files:
        basename = os.path.basename(file)
        # front_algorithm_instance_pXXX_gYYY.csv
        parts = basename.replace('.csv', '').split('_')
        
        try:
            algo = parts[1]
            instance = parts[2]
            pop_gen_key = f"{parts[3]}_{parts[4]}"
            key = (algo, instance, pop_gen_key)
            
            df = pd.read_csv(file, header=None, names=['seed', 'f1', 'f2'])
            fronts[key] = df
            print(f"  Loaded {file}: {len(df)} points")
            
        except Exception as e:
            print(f"Warning: Could not parse {file}: {e}")
    
    return fronts


def compute_reference_front(fronts_dict, instance):
    """Compute reference Pareto front for an instance"""
    all_points = []
    
    for (algo, inst, pop_gen), df in fronts_dict.items():
        if inst == instance:
            points = list(zip(df['f1'].values, df['f2'].values))
            all_points.extend(points)
    
    all_points = dedupe_points(all_points)
    
    # Find non-dominated points
    ref_front = []
    for p1 in all_points:
        dominated = False
        for p2 in all_points:
            if p2 != p1:
                if p2[0] <= p1[0] and p2[1] <= p1[1]:
                    if p2[0] < p1[0] or p2[1] < p1[1]:
                        dominated = True
                        break
        if not dominated:
            ref_front.append(p1)
    
    return dedupe_points(ref_front)


def compute_igd_for_runs(summary_clean_df, fronts_dict):
    """Compute IGD for each run"""
    
    # Get unique instances
    instances = summary_clean_df['Instance'].unique()
    ref_fronts = {}
    
    print("\n" + "="*80)
    print("Computing Reference Fronts")
    print("="*80)
    for instance in instances:
        ref_fronts[instance] = compute_reference_front(fronts_dict, instance)
        print(f"{instance}: {len(ref_fronts[instance])} points")
    
    # Compute IGD for each run
    igd_values = []
    
    for idx, row in summary_clean_df.iterrows():
        algo = row['Algorithm']
        instance = row['Instance']
        pop_size = row['PopSize']
        generations = row['Generations']
        seed = row['seed']
        
        pop_gen_key = f"p{pop_size}_g{generations}"
        key = (algo, instance, pop_gen_key)
        
        igd = np.nan
        if key in fronts_dict and instance in ref_fronts:
            df = fronts_dict[key]
            seed_points = df[df['seed'] == seed]
            
            if len(seed_points) > 0:
                approx_points = list(zip(seed_points['f1'].values, seed_points['f2'].values))
                ref_points = ref_fronts[instance]
                
                if approx_points and ref_points:
                    igd = igd_2d(approx_points, ref_points)
        
        igd_values.append(igd)
    
    summary_clean_df['IGD'] = igd_values
    return summary_clean_df


def compute_coverage_metrics(fronts_dict):
    """Compute coverage between algorithms"""
    coverage_results = []
    
    by_config = defaultdict(list)
    for (algo, instance, pop_gen), df in fronts_dict.items():
        by_config[(instance, pop_gen)].append((algo, df))
    
    for (instance, pop_gen), algo_fronts in by_config.items():
        if len(algo_fronts) < 2:
            continue
        
        for i, (algo1, df1) in enumerate(algo_fronts):
            for j, (algo2, df2) in enumerate(algo_fronts):
                if i >= j:
                    continue
                
                points1 = dedupe_points(list(zip(df1['f1'].values, df1['f2'].values)))
                points2 = dedupe_points(list(zip(df2['f1'].values, df2['f2'].values)))
                
                if points1 and points2:
                    c_12 = coverage_C(points1, points2)
                    c_21 = coverage_C(points2, points1)
                    
                    coverage_results.append({
                        'Instance': instance,
                        'Config': pop_gen,
                        'Algorithm_A': algo1,
                        'Algorithm_B': algo2,
                        'C(A,B)': round(c_12, 4),
                        'C(B,A)': round(c_21, 4)
                    })
    
    return pd.DataFrame(coverage_results)


def generate_summary_clean_tables(df):
    """Generate summary_clean tables for the report"""
    
    print("\n" + "="*80)
    print("TABLE 1: PERFORMANCE BY ALGORITHM AND INSTANCE")
    print("="*80)
    
    table1 = df.groupby(['Algorithm', 'Instance']).agg({
        'time_s': ['mean', 'std'],
        'front_size': ['mean', 'std'],
        'hv': ['mean', 'std'],
        'IGD': ['mean', 'std']
    }).round(4)
    
    print(table1)
    table1.to_csv('results/table1_algo_instance.csv')
    print("\nSaved: results/table1_algo_instance.csv")
    
    print("\n" + "="*80)
    print("TABLE 2: PERFORMANCE BY PARAMETERS (AVERAGED ACROSS INSTANCES)")
    print("="*80)
    
    table2 = df.groupby(['Algorithm', 'PopSize', 'Generations']).agg({
        'time_s': 'mean',
        'front_size': 'mean',
        'hv': 'mean',
        'IGD': 'mean'
    }).round(4)
    
    print(table2)
    table2.to_csv('results/table2_parameters.csv')
    print("\nSaved: results/table2_parameters.csv")
    
    print("\n" + "="*80)
    print("TABLE 3: RUNTIME COMPARISON")
    print("="*80)
    
    table3 = df.groupby(['Algorithm', 'Instance', 'PopSize', 'Generations'])['time_s'].mean().reset_index()
    table3_pivot = table3.pivot_table(index=['Instance', 'PopSize', 'Generations'], 
                                      columns='Algorithm', 
                                      values='time_s').round(4)
    print(table3_pivot)
    table3_pivot.to_csv('results/table3_runtime.csv')
    print("\nSaved: results/table3_runtime.csv")
    
    print("\n" + "="*80)
    print("BEST CONFIGURATION PER INSTANCE (by HV)")
    print("="*80)
    
    best = df.loc[df.groupby(['Algorithm', 'Instance'])['hv'].idxmax()]
    print(best[['Algorithm', 'Instance', 'PopSize', 'Generations', 'hv', 'IGD', 'time_s']])


def main():
    print("="*80)
    print("MOVRP RESULTS ANALYSIS")
    print("="*80)
    
    # Load data
    summary_clean_df = load_summary_clean()
    if summary_clean_df is None:
        return
    
    fronts_dict = load_pareto_fronts()
    if not fronts_dict:
        print("Warning: No front files found.")
        return
    
    # Compute IGD
    print("\n" + "="*80)
    print("Computing IGD for all runs...")
    print("="*80)
    summary_clean_df = compute_igd_for_runs(summary_clean_df, fronts_dict)
    
    # Save updated summary_clean
    summary_clean_df.to_csv('results/summary_clean_with_metrics.csv', index=False)
    print("Saved: results/summary_clean_with_metrics.csv")
    
    # Compute coverage
    print("\n" + "="*80)
    print("Computing Coverage Metrics")
    print("="*80)
    coverage_df = compute_coverage_metrics(fronts_dict)
    if len(coverage_df) > 0:
        print(coverage_df)
        coverage_df.to_csv('results/coverage_metrics.csv', index=False)
        print("\nSaved: results/coverage_metrics.csv")
    
    # Generate summary_clean tables
    generate_summary_clean_tables(summary_clean_df)
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETE!")
    print("="*80)
    print("\nGenerated files:")
    print("  - results/summary_clean_with_metrics.csv")
    print("  - results/table1_algo_instance.csv")
    print("  - results/table2_parameters.csv")
    print("  - results/table3_runtime.csv")
    print("  - results/coverage_metrics.csv")


if __name__ == '__main__':
    main()