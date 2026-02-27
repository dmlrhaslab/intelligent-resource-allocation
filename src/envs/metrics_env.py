"""
Environment with detailed metrics tracking
"""

import numpy as np
from typing import Dict
from .base_env import SimpleHPCEnv


class SimpleHPCEnvWithMetrics(SimpleHPCEnv):
    """Environment version that tracks detailed metrics"""
    
    def __init__(self, config: dict | None = None):
        super().__init__(config)
        self.metrics_history = []
        
    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        
        # Additional metrics
        self.resource_time_integral = 0.0
        self.last_time = 0.0
        self.completed_jobs_history = []
        self.utilization_snapshots = []
        
        # Track job IDs that were running in previous step
        self.prev_running_job_ids = set()
        
        return obs, info
    
    def step(self, action):
        # Record utilization before step
        time_delta_prev = self.current_time - self.last_time
        if time_delta_prev > 0:
            used_nodes = self.total_nodes - self.free_nodes
            self.resource_time_integral += used_nodes * time_delta_prev
            
            self.utilization_snapshots.append({
                'time': self.current_time,
                'utilization': used_nodes / self.total_nodes,
                'pending': len(self.pending_jobs),
                'running': len(self.running_jobs),
            })
        
        self.last_time = self.current_time
        
        # Store current running job IDs and their details
        jobs_snapshot = {}
        for job in self.running_jobs:
            jobs_snapshot[job['job_id']] = {
                'job_id': job['job_id'],
                'submit_time': job['submit_time'],
                'start_time': job['start_time'],
                'req_nodes': job['req_nodes'],
                'walltime': job['walltime'],
            }
        
        # Execute normal step
        obs, reward, terminated, truncated, info = super().step(action)
        
        # Find jobs that completed (were running before but not now)
        current_running_ids = set(j['job_id'] for j in self.running_jobs)
        completed_ids = set(jobs_snapshot.keys()) - current_running_ids
        
        # Record completed jobs with details
        for job_id in completed_ids:
            job_info = jobs_snapshot[job_id]
            
            wait_time = job_info['start_time'] - job_info['submit_time']
            turnaround_time = self.current_time - job_info['submit_time']
            slowdown = turnaround_time / max(job_info['walltime'], 1.0)
            
            self.completed_jobs_history.append({
                'job_id': job_info['job_id'],
                'submit_time': job_info['submit_time'],
                'start_time': job_info['start_time'],
                'end_time': self.current_time,
                'wait_time': wait_time,
                'turnaround_time': turnaround_time,
                'slowdown': slowdown,
                'req_nodes': job_info['req_nodes'],
                'walltime': job_info['walltime'],
            })
        
        return obs, reward, terminated, truncated, info
    
    def get_metrics(self) -> Dict:
        """Return final episode metrics"""
        if self.jobs_completed == 0:
            return {
                'jobs_completed': 0,
                'avg_wait_time': 0,
                'avg_slowdown': 0,
                'avg_turnaround_time': 0,
                'resource_utilization': 0,
            }
        
        total_time = max(self.current_time, 1.0)
        max_resource_time = self.total_nodes * total_time
        
        return {
            'jobs_completed': self.jobs_completed,
            'avg_wait_time': self.total_wait_time / self.jobs_completed,
            'avg_slowdown': self.total_slowdown / self.jobs_completed,
            'avg_turnaround_time': self.total_turnaround_time / self.jobs_completed,
            'resource_utilization': self.resource_time_integral / max_resource_time,
            'total_time': total_time,
            'completed_jobs_details': self.completed_jobs_history,
        }