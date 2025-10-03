"""
Plotting script for MOVRP results
Creates all visualizations needed for the report
"""
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import glob
import os

plt.style.use('seaborn-v0_8-darkgrid')
os.makedirs('results/plots', exist_ok=True)


def plot_pareto_fronts_by_instance():
    """Plot Pareto fronts for each instance, comparing algorithms"""
    
    # Try both possible filenames
    if os.path.exists('results/summary_with_metrics.csv'):
        summary = pd.read_csv('results/summary_with_metrics.csv')
    else:
        summary = pd.read_csv('results/summary_clean_with_metrics.csv')
    instances = summary['Instance'].unique()
    
    for instance in instances:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f'Pareto Fronts: {instance}', fontsize=14, fontweight='bold')
        
        # Get best configuration for each algorithm
        inst_data = summary[summary['Instance'] == instance]
        
        for algo in ['nsga2', 'spea2']:
            algo_data = inst_data[inst_data['Algorithm'] == algo]
            if len(algo_data) == 0:
                continue
            
            # Get best run by HV
            best_config = algo_data.groupby(['PopSize', 'Generations'])['hv'].mean().idxmax()
            pop, gen = best_config
            
            # Load front file
            front_file = f'results/front_{algo}_{instance}_p{pop}_g{gen}.csv'
            if os.path.exists(front_file):
                df = pd.read_csv(front_file, header=None, names=['seed', 'f1', 'f2'])
                
                # Plot 1: All points from all runs
                axes[0].scatter(df['f1'], df['f2'], alpha=0.3, s=20, label=f'{algo.upper()}')
                
                # Plot 2: Best front (from best seed by HV)
                best_seed = algo_data.loc[algo_data['hv'].idxmax(), 'seed']
                best_front = df[df['seed'] == best_seed]
                axes[1].scatter(best_front['f1'], best_front['f2'], alpha=0.7, s=30, label=f'{algo.upper()}')
        
        axes[0].set_xlabel('Total Distance')
        axes[0].set_ylabel('Route Balance (Max Route Length)')
        axes[0].set_title('All Runs (Best Config)')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        axes[1].set_xlabel('Total Distance')
        axes[1].set_ylabel('Route Balance (Max Route Length)')
        axes[1].set_title('Best Front (Best Seed)')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'results/plots/pareto_front_{instance}.png', dpi=300, bbox_inches='tight')
        print(f"Saved: results/plots/pareto_front_{instance}.png")
        plt.close()


def plot_convergence_metrics():
    """Plot convergence metrics (HV and IGD) comparison"""
    
    # Try both possible filenames
    if os.path.exists('results/summary_with_metrics.csv'):
        summary = pd.read_csv('results/summary_with_metrics.csv')
    else:
        summary = pd.read_csv('results/summary_clean_with_metrics.csv')
    instances = summary['Instance'].unique()
    
    for instance in instances:
        inst_data = summary[summary['Instance'] == instance]
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle(f'Convergence Metrics: {instance}', fontsize=14, fontweight='bold')
        
        # Group by algorithm and parameters
        grouped = inst_data.groupby(['Algorithm', 'PopSize', 'Generations']).agg({
            'hv': ['mean', 'std'],
            'IGD': ['mean', 'std']
        }).reset_index()
        
        # Plot HV
        for algo in ['nsga2', 'spea2']:
            algo_data = grouped[grouped['Algorithm'] == algo]
            x_labels = [f"P{row['PopSize']}\nG{row['Generations']}" 
                       for _, row in algo_data.iterrows()]
            x_pos = np.arange(len(x_labels))
            
            axes[0].errorbar(x_pos, algo_data[('hv', 'mean')], 
                           yerr=algo_data[('hv', 'std')],
                           marker='o', label=algo.upper(), capsize=5)
        
        axes[0].set_xlabel('Configuration')
        axes[0].set_ylabel('Hypervolume (higher is better)')
        axes[0].set_title('Hypervolume by Configuration')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        if len(x_labels) > 0:
            axes[0].set_xticks(range(len(x_labels)))
            axes[0].set_xticklabels(x_labels, rotation=45, ha='right')
        
        # Plot IGD
        for algo in ['nsga2', 'spea2']:
            algo_data = grouped[grouped['Algorithm'] == algo]
            x_labels = [f"P{row['PopSize']}\nG{row['Generations']}" 
                       for _, row in algo_data.iterrows()]
            x_pos = np.arange(len(x_labels))
            
            axes[1].errorbar(x_pos, algo_data[('IGD', 'mean')], 
                           yerr=algo_data[('IGD', 'std')],
                           marker='s', label=algo.upper(), capsize=5)
        
        axes[1].set_xlabel('Configuration')
        axes[1].set_ylabel('IGD (lower is better)')
        axes[1].set_title('Inverted Generational Distance')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        if len(x_labels) > 0:
            axes[1].set_xticks(range(len(x_labels)))
            axes[1].set_xticklabels(x_labels, rotation=45, ha='right')
        
        plt.tight_layout()
        plt.savefig(f'results/plots/convergence_{instance}.png', dpi=300, bbox_inches='tight')
        print(f"Saved: results/plots/convergence_{instance}.png")
        plt.close()


def plot_diversity_metrics():
    """Plot front size (diversity indicator) comparison"""
    
    # Try both possible filenames
    if os.path.exists('results/summary_with_metrics.csv'):
        summary = pd.read_csv('results/summary_with_metrics.csv')
    else:
        summary = pd.read_csv('results/summary_clean_with_metrics.csv')
    instances = summary['Instance'].unique()
    
    fig, axes = plt.subplots(1, len(instances), figsize=(6*len(instances), 5))
    if len(instances) == 1:
        axes = [axes]
    
    fig.suptitle('Diversity: Pareto Front Size', fontsize=14, fontweight='bold')
    
    for idx, instance in enumerate(instances):
        inst_data = summary[summary['Instance'] == instance]
        
        grouped = inst_data.groupby(['Algorithm', 'PopSize', 'Generations']).agg({
            'front_size': ['mean', 'std']
        }).reset_index()
        
        for algo in ['nsga2', 'spea2']:
            algo_data = grouped[grouped['Algorithm'] == algo]
            x_labels = [f"P{row['PopSize']}\nG{row['Generations']}" 
                       for _, row in algo_data.iterrows()]
            x_pos = np.arange(len(x_labels))
            
            axes[idx].errorbar(x_pos, algo_data[('front_size', 'mean')], 
                             yerr=algo_data[('front_size', 'std')],
                             marker='o', label=algo.upper(), capsize=5)
        
        axes[idx].set_xlabel('Configuration')
        axes[idx].set_ylabel('Front Size')
        axes[idx].set_title(f'{instance}')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3)
        if len(x_labels) > 0:
            axes[idx].set_xticks(range(len(x_labels)))
            axes[idx].set_xticklabels(x_labels, rotation=45, ha='right')
    
    plt.tight_layout()
    plt.savefig('results/plots/diversity_frontsize.png', dpi=300, bbox_inches='tight')
    print("Saved: results/plots/diversity_frontsize.png")
    plt.close()


def plot_runtime_comparison():
    """Plot runtime by configuration"""
    
    # Try both possible filenames
    if os.path.exists('results/summary_with_metrics.csv'):
        summary = pd.read_csv('results/summary_with_metrics.csv')
    else:
        summary = pd.read_csv('results/summary_clean_with_metrics.csv')
    
    grouped = summary.groupby(['Algorithm', 'Instance', 'PopSize', 'Generations'])['time_s'].mean().reset_index()
    
    instances = grouped['Instance'].unique()
    fig, axes = plt.subplots(1, len(instances), figsize=(6*len(instances), 5))
    if len(instances) == 1:
        axes = [axes]
    
    fig.suptitle('Runtime Comparison', fontsize=14, fontweight='bold')
    
    for idx, instance in enumerate(instances):
        inst_data = grouped[grouped['Instance'] == instance]
        
        algos = ['nsga2', 'spea2']
        x_labels = []
        nsga2_times = []
        spea2_times = []
        
        for _, row in inst_data.iterrows():
            label = f"P{row['PopSize']}\nG{row['Generations']}"
            if label not in x_labels:
                x_labels.append(label)
            
            if row['Algorithm'] == 'nsga2':
                nsga2_times.append(row['time_s'])
            else:
                spea2_times.append(row['time_s'])
        
        x = np.arange(len(x_labels))
        width = 0.35
        
        axes[idx].bar(x - width/2, nsga2_times[:len(x_labels)], width, label='NSGA2')
        axes[idx].bar(x + width/2, spea2_times[:len(x_labels)], width, label='SPEA2')
        
        axes[idx].set_xlabel('Configuration')
        axes[idx].set_ylabel('Time (seconds)')
        axes[idx].set_title(f'{instance}')
        axes[idx].set_xticks(x)
        axes[idx].set_xticklabels(x_labels, rotation=45, ha='right')
        axes[idx].legend()
        axes[idx].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('results/plots/runtime_comparison.png', dpi=300, bbox_inches='tight')
    print("Saved: results/plots/runtime_comparison.png")
    plt.close()


def plot_parameter_sensitivity():
    """Plot how metrics change with parameters"""
    
    # Try both possible filenames
    if os.path.exists('results/summary_with_metrics.csv'):
        summary = pd.read_csv('results/summary_with_metrics.csv')
    else:
        summary = pd.read_csv('results/summary_clean_with_metrics.csv')
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Parameter Sensitivity Analysis', fontsize=14, fontweight='bold')
    
    # Effect of population size
    pop_grouped = summary.groupby(['Algorithm', 'PopSize']).agg({
        'hv': 'mean',
        'IGD': 'mean'
    }).reset_index()
    
    for algo in ['nsga2', 'spea2']:
        algo_data = pop_grouped[pop_grouped['Algorithm'] == algo]
        axes[0, 0].plot(algo_data['PopSize'], algo_data['hv'], marker='o', label=algo.upper())
        axes[0, 1].plot(algo_data['PopSize'], algo_data['IGD'], marker='s', label=algo.upper())
    
    axes[0, 0].set_xlabel('Population Size')
    axes[0, 0].set_ylabel('Hypervolume')
    axes[0, 0].set_title('Effect of Population Size on Convergence')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].set_xlabel('Population Size')
    axes[0, 1].set_ylabel('IGD')
    axes[0, 1].set_title('Effect of Population Size on IGD')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Effect of generations
    gen_grouped = summary.groupby(['Algorithm', 'Generations']).agg({
        'hv': 'mean',
        'IGD': 'mean'
    }).reset_index()
    
    for algo in ['nsga2', 'spea2']:
        algo_data = gen_grouped[gen_grouped['Algorithm'] == algo]
        axes[1, 0].plot(algo_data['Generations'], algo_data['hv'], marker='o', label=algo.upper())
        axes[1, 1].plot(algo_data['Generations'], algo_data['IGD'], marker='s', label=algo.upper())
    
    axes[1, 0].set_xlabel('Generations')
    axes[1, 0].set_ylabel('Hypervolume')
    axes[1, 0].set_title('Effect of Generations on Convergence')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].set_xlabel('Generations')
    axes[1, 1].set_ylabel('IGD')
    axes[1, 1].set_title('Effect of Generations on IGD')
    axes[1, 1].legend()
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('results/plots/parameter_sensitivity.png', dpi=300, bbox_inches='tight')
    print("Saved: results/plots/parameter_sensitivity.png")
    plt.close()


def main():
    print("="*80)
    print("CREATING PLOTS FOR REPORT")
    print("="*80)
    
    # Check for both possible filenames
    summary_file = None
    if os.path.exists('results/summary_with_metrics.csv'):
        summary_file = 'results/summary_with_metrics.csv'
    elif os.path.exists('results/summary_clean_with_metrics.csv'):
        summary_file = 'results/summary_clean_with_metrics.csv'
    else:
        print("ERROR: Run analyze_results.py first!")
        return
    
    print(f"Using: {summary_file}")
    print("\n1. Plotting Pareto fronts...")
    plot_pareto_fronts_by_instance()
    
    print("\n2. Plotting convergence metrics...")
    plot_convergence_metrics()
    
    print("\n3. Plotting diversity metrics...")
    plot_diversity_metrics()
    
    print("\n4. Plotting runtime comparison...")
    plot_runtime_comparison()
    
    print("\n5. Plotting parameter sensitivity...")
    plot_parameter_sensitivity()
    
    print("\n" + "="*80)
    print("ALL PLOTS CREATED!")
    print("="*80)
    print("\nPlots saved in: results/plots/")
    print("Use these in your report.")


if __name__ == '__main__':
    main()