"""
Baseline scheduling policies
"""

from typing import Dict
from ..envs.metrics_env import SimpleHPCEnvWithMetrics


def evaluate_fcfs(env: SimpleHPCEnvWithMetrics) -> Dict:
    """FCFS baseline - First Come First Served"""
    obs, _ = env.reset()
    done = False
    
    while not done:
        if len(env.pending_jobs) > 0:
            # Find job with earliest submit_time
            oldest_idx = 0
            oldest_time = env.pending_jobs[0]['submit_time']
            
            for i in range(1, len(env.pending_jobs)):
                if env.pending_jobs[i]['submit_time'] < oldest_time:
                    oldest_idx = i
                    oldest_time = env.pending_jobs[i]['submit_time']
            
            # Get sorted list for action mapping
            sorted_pending = sorted(env.pending_jobs, key=lambda j: j['walltime'])
            
            # Find position of oldest job in sorted list
            oldest_job_id = env.pending_jobs[oldest_idx]['job_id']
            action = 1  # Default
            
            for i, job in enumerate(sorted_pending):
                if job['job_id'] == oldest_job_id:
                    action = i + 1
                    break
        else:
            action = 0
        
        obs, reward, done, truncated, info = env.step(action)
    
    return env.get_metrics()


def evaluate_sjf(env: SimpleHPCEnvWithMetrics) -> Dict:
    """SJF baseline - Shortest Job First"""
    obs, _ = env.reset()
    done = False
    
    while not done:
        # Action 1 always picks shortest job (env already sorts by walltime)
        action = 1 if len(env.pending_jobs) > 0 else 0
        obs, reward, done, truncated, info = env.step(action)
    
    return env.get_metrics()


def evaluate_ljf(env: SimpleHPCEnvWithMetrics) -> Dict:
    """LJF baseline - Longest Job First"""
    obs, _ = env.reset()
    done = False
    
    while not done:
        if len(env.pending_jobs) > 0:
            # Pick longest job (last in sorted list)
            sorted_pending = sorted(env.pending_jobs, key=lambda j: j['walltime'])
            action = min(len(sorted_pending), env.window_size)
        else:
            action = 0
        
        obs, reward, done, truncated, info = env.step(action)
    
    return env.get_metrics()