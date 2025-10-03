"""
Main entry point for running MOVRP experiments
"""
import argparse
import time
import os, csv


from src.problem.cvrp_reader import read_cvrp_file
from src.algorithms.nsga2 import NSGA2
from src.algorithms.spea2 import SPEA2
from src.problem.solution import CVRPSolution

from src.eval.metrics import hypervolume_2d, dedupe_points

def main():
    parser = argparse.ArgumentParser(description='Multi-Objective CVRP Solver')
    parser.add_argument('--algorithm', choices=['nsga2', 'spea2'], 
                       default='nsga2', help='Algorithm to use')
    parser.add_argument('--instance', required=True, 
                       help='Path to CVRP instance file')
    parser.add_argument('--runs', type=int, default=1, 
                       help='Number of independent runs')
    parser.add_argument('--pop-size', type=int, default=100, 
                       help='Population size')
    parser.add_argument('--generations', type=int, default=500, 
                       help='Number of generations')
    parser.add_argument('--crossover-prob', type=float, default=0.7, 
                       help='Crossover probability')
    parser.add_argument('--mutation-prob', type=float, default=0.2, 
                       help='Mutation probability')
    parser.add_argument('--seed', type=int, default=None,
                       help='Random seed (for reproducibility)')
    
    args = parser.parse_args()
    
    # Load problem instance
    print(f"Loading instance: {args.instance}")
    instance = read_cvrp_file(args.instance)
    print(instance)
    print(f"Capacity: {instance.capacity}")
    print(f"Customers: {len(instance.customers)}\n")

    os.makedirs("results", exist_ok=True)
    summary_path = "results/summary.csv"
    front_path = f"results/front_{args.algorithm}_{instance.name}_p{args.pop_size}_g{args.generations}.csv"
    
    # Run experiments
    all_fronts = []
    all_evals = []
    all_times = []

    if not os.path.exists(summary_path):
        with open(summary_path, 'w', newline="") as f:
            w = csv.writer(f)
            w.writerow(["Algorithm", "Instance", "PopSize", "Generations", "Runs", "cxp", "mut", "seed", "time_s", "#evals", "front_size", "hv"])


    for run in range(args.runs):
        print(f"\n{'='*60}")
        print(f"Run {run + 1}/{args.runs}")
        print(f"{'='*60}")

        run_seed = None if args.seed is None else (args.seed + run)
        
        if args.algorithm == 'nsga2':
            algorithm = NSGA2(
                instance,
                pop_size=args.pop_size,
                generations=args.generations,
                crossover_prob=args.crossover_prob,
                mutation_prob=args.mutation_prob,
                seed=run_seed
            )
        elif args.algorithm.lower() == 'spea2':
            algorithm = SPEA2(
                instance,
                pop_size=args.pop_size,
                generations=args.generations,
                crossover_prob=args.crossover_prob,
                mutation_prob=args.mutation_prob,
                seed=run_seed
            )

        CVRPSolution.EVAL_COUNTER = 0 # Reset evaluation counter each run

        start_time = time.time()
        pareto_front = algorithm.run()
        elapsed = time.time() - start_time
        evals = CVRPSolution.EVAL_COUNTER
        
        all_fronts.append(pareto_front)
        all_evals.append(evals)
        all_times.append(elapsed)

        pts = [(sol.total_distance, sol.route_balance) for sol in pareto_front]
        pts = dedupe_points(pts)
        if pts:
            r1 = max(p[0] for p in pts) * 1.1
            r2 = max(p[1] for p in pts) * 1.1
            hv = hypervolume_2d(pts, (r1, r2))
        else:
            hv = 0.0

        with open(summary_path, 'a', newline="") as f:
            w = csv.writer(f)
            w.writerow([
                args.algorithm, instance.name, args.pop_size, args.generations,
                args.runs, args.crossover_prob, args.mutation_prob, run_seed,
                f"{elapsed:.4f}", evals, len(pareto_front), f"{hv:.6f}"
            ])

        with open(front_path, "a", newline="") as f:
            w = csv.writer(f)
            for (f1, f2) in pts:
                w.writerow([run_seed, f"{f1:.6f}", f"{f2:.6f}"])

        print(f"\nRun completed in {elapsed:.2f} seconds")
        print(f"Pareto front size: {len(pareto_front)}")
        
        # Show up to 5 unique samples to avoid duplicate lines
        print("\nSample solutions from Pareto front:")
        shown = 0
        seen = set()
        for sol in pareto_front:
            key = (round(sol.total_distance, 2), round(sol.route_balance, 2))
            if key in seen:
                continue
            seen.add(key)
            shown += 1
            print(f"  {shown}. Distance: {sol.total_distance:.2f}, "
                  f"Balance: {sol.route_balance:.2f}, Routes: {len(sol.routes)}")
            if shown == 5:
                break
    
    # Summary
    print(f"\n{'='*60}")
    print("Summary")
    print(f"{'='*60}")
    print(f"Algorithm: {args.algorithm.upper()}")
    print(f"Instance: {instance.name}")
    print(f"Runs completed: {len(all_fronts)}")
    avg_front = sum(len(f) for f in all_fronts) / max(1, len(all_fronts))
    print(f"Average Pareto front size: {avg_front:.1f}")
    print(f"Total evaluations across all runs: {sum(all_evals)}")
    print(f"Total time across all runs: {sum(all_times):.2f} s")

if __name__ == '__main__':
    main()