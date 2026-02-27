"""
Visualization and metrics saving utilities
"""

import json
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict


def save_metrics(metrics_dict: Dict[str, Dict], output_path: str | Path):
    """
    Save metrics to JSON file
    
    Args:
        metrics_dict: Dictionary of {method_name: metrics}
        output_path: Path to save JSON file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Remove non-serializable fields
    clean_metrics = {}
    for method, metrics in metrics_dict.items():
        clean_metrics[method] = {
            k: v for k, v in metrics.items() 
            if k != 'completed_jobs_details'  # Too large for JSON
        }
    
    with open(output_path, 'w') as f:
        json.dump(clean_metrics, f, indent=2)
    
    print(f"Metrics saved: {output_path}")


def plot_comparison(
    metrics_dict: Dict[str, Dict], 
    output_dir: str | Path
):
    """
    Create comparative plots of evaluation metrics
    
    Args:
        metrics_dict: Dictionary of {method_name: metrics}
        output_dir: Directory to save plots
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    methods = list(metrics_dict.keys())
    
    # Define metrics to plot
    metrics_to_plot = [
        ('avg_wait_time', 'Average Wait Time (hours)', 3600),
        ('avg_slowdown', 'Average Slowdown', 1),
        ('resource_utilization', 'Resource Utilization (%)', 0.01),
        ('avg_turnaround_time', 'Average Turnaround Time (hours)', 3600),
    ]
    
    # Create 2x2 subplot
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    for idx, (metric_key, metric_label, scale) in enumerate(metrics_to_plot):
        ax = axes[idx // 2, idx % 2]
        
        # Extract values
        values = []
        for method in methods:
            if metric_key in metrics_dict[method]:
                value = metrics_dict[method][metric_key] / scale
                values.append(value)
            else:
                print(f"Warning: '{metric_key}' not found in '{method}'")
                values.append(0)
        
        # Color: green for RL Agent, blue for others
        colors = ['#2ecc71' if m == 'RL Agent' else '#3498db' for m in methods]
        
        # Plot bars
        bars = ax.bar(methods, values, color=colors, alpha=0.8, edgecolor='black')
        
        # Labels and title
        ax.set_ylabel(metric_label, fontsize=12, fontweight='bold')
        ax.set_title(metric_label, fontsize=14, fontweight='bold')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Add value labels on bars
        for bar, value in zip(bars, values):
            height = bar.get_height()
            if height > 0:
                ax.text(
                    bar.get_x() + bar.get_width()/2., 
                    height,
                    f'{height:.2f}',
                    ha='center', 
                    va='bottom', 
                    fontsize=10,
                    fontweight='bold'
                )
        
        # Rotate x labels if needed
        ax.tick_params(axis='x', rotation=15)
    
    plt.tight_layout()
    
    # Save plot
    plot_path = output_dir / 'comparison.png'
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved: {plot_path}")
    
    plt.close()