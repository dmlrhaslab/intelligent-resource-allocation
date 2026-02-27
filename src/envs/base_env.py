"""
Base HPC scheduling environment
"""

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium import spaces
from typing import Dict, List


class SimpleHPCEnv(gym.Env):
    """Base environment for HPC job scheduling"""
    
    def __init__(self, config: dict | None = None):
        config = config or {}
        self.csv_path = config.get("csv_path")
        self.total_nodes = config.get("total_nodes", 10000)
        self.window_size = config.get("window_size", 60)
        self.max_walltime = config.get("max_walltime", 86400.0 * 3)
        self.max_jobs_per_episode = config.get("max_jobs_per_episode", 500)
        
        if self.csv_path is None:
            raise ValueError("csv_path must be provided in config")
        
        # Load and prepare data
        self.df = pd.read_csv(self.csv_path)
        self.df['submit_time'] = self.df['interval'].cumsum()
        self.df = self.df.sort_values('submit_time').reset_index(drop=True)

        self.max_nodes = max(self.df['node_num'].max(), self.total_nodes)
        self.max_wall = self.df['wall_time'].max() or 86400.0

        # Observation space
        job_feats = 4
        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(self.window_size * job_feats + 6,),
            dtype=np.float32
        )
        
        # Action space: 0=no-op, 1..window_size=schedule job
        self.action_space = spaces.Discrete(self.window_size + 1)

        self.reset()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.current_time = 0.0
        self.free_nodes = self.total_nodes
        self.pending_jobs: List[Dict] = []
        self.running_jobs: List[Dict] = []
        self.job_idx = 0
        self.step_count = 0
        self.jobs_completed = 0
        self.jobs_started = 0
        
        self.total_wait_time = 0.0
        self.total_slowdown = 0.0
        self.total_turnaround_time = 0.0  # Initialize here

        self._advance_arrivals()
        return self._get_obs(), {}

    def _advance_arrivals(self):
        """Add all jobs that have arrived by current_time"""
        while self.job_idx < len(self.df):
            row = self.df.iloc[self.job_idx]
            submit_time = float(row['submit_time'])
            
            if submit_time <= self.current_time:
                self.pending_jobs.append({
                    'req_nodes': int(row['node_num']),
                    'walltime': float(row['wall_time']),
                    'submit_time': submit_time,
                    'age': 0.0,
                    'job_id': self.job_idx,
                })
                self.job_idx += 1
            else:
                break

    def _get_obs(self):
        """Generate current state observation"""
        sorted_pending = sorted(self.pending_jobs, key=lambda j: j['walltime'])
        top_jobs = sorted_pending[:self.window_size]

        job_vec = []
        for job in top_jobs:
            job_vec.extend([
                float(job['req_nodes'] / self.max_nodes),
                float(job['walltime'] / self.max_walltime),
                float(min(job['age'] / 86400.0, 1.0)),
                1.0
            ])

        while len(job_vec) < self.window_size * 4:
            job_vec.extend([0.0] * 4)

        cluster_vec = [
            float(self.free_nodes / self.total_nodes),
            float(min(len(self.pending_jobs) / 500.0, 1.0)),
            float(min(len(self.running_jobs) / 200.0, 1.0)),
            float(min(self.current_time / (86400 * 30), 1.0)),
            float(self.job_idx / max(1, len(self.df))),
            1.0 if self.free_nodes <= 0 else 0.0
        ]

        obs = np.array(job_vec + cluster_vec, dtype=np.float32)
        return np.clip(obs, 0.0, 1.0)

    def step(self, action):
        reward = 0.0
        
        # Calculate next event
        next_arrival = float('inf')
        if self.job_idx < len(self.df):
            next_arrival = self.df.iloc[self.job_idx]['submit_time']
        
        next_completion = float('inf')
        if self.running_jobs:
            next_completion = min(j['remaining'] for j in self.running_jobs)
        
        events = []
        if next_arrival < float('inf'):
            time_to_arrival = next_arrival - self.current_time
            if time_to_arrival > 0:
                events.append(time_to_arrival)
        
        if next_completion < float('inf'):
            events.append(next_completion)
        
        if events:
            time_delta = min(events)
        else:
            if len(self.pending_jobs) == 0 and len(self.running_jobs) == 0:
                time_delta = 0.0
            else:
                time_delta = 3600.0
        
        if time_delta < 0 or np.isnan(time_delta):
            time_delta = 1.0
        
        self.current_time += time_delta
        
        # Update jobs
        for j in self.pending_jobs:
            j['age'] += time_delta
        
        for j in self.running_jobs:
            j['remaining'] -= time_delta
        
        # Terminate completed jobs
        still_running = []
        for job in self.running_jobs:
            if job['remaining'] <= 0:
                self.free_nodes += job['req_nodes']
                self.jobs_completed += 1
                
                wait_time = job['start_time'] - job['submit_time']
                turnaround = self.current_time - job['submit_time']
                slowdown = turnaround / max(job['walltime'], 1.0)
                
                self.total_wait_time += wait_time
                self.total_slowdown += slowdown
                self.total_turnaround_time += turnaround
                
                # Mark for metrics collection
                job['just_completed'] = True
                job['completion_time'] = self.current_time
                
                reward += 15.0
                
                wait_hours = wait_time / 3600.0
                if wait_hours < 1.0:
                    reward += 5.0
                elif wait_hours < 24.0:
                    reward += 2.0
            else:
                still_running.append(job)
        
        self.running_jobs = still_running
        
        # Process arrivals
        self._advance_arrivals()
        
        # Execute action
        if action > 0 and self.pending_jobs:
            sorted_pending = sorted(self.pending_jobs, key=lambda j: j['walltime'])
            idx = min(action - 1, len(sorted_pending) - 1)
            job = sorted_pending[idx]
            
            if job['req_nodes'] <= self.free_nodes:
                self.pending_jobs.remove(job)
                self.free_nodes -= job['req_nodes']
                self.jobs_started += 1
                
                self.running_jobs.append({
                    'req_nodes': job['req_nodes'],
                    'remaining': job['walltime'],
                    'walltime': job['walltime'],
                    'submit_time': job['submit_time'],
                    'start_time': self.current_time,
                    'job_id': job['job_id'],
                })
                
                reward += 2.0
            else:
                reward -= 3.0
        
        # Penalties
        if len(self.pending_jobs) > 0:
            queue_penalty = min(len(self.pending_jobs) / 100.0, 3.0)
            reward -= 0.1 * queue_penalty
        
        if len(self.pending_jobs) > 0 and self.free_nodes > 0:
            idle_ratio = self.free_nodes / self.total_nodes
            reward -= 0.5 * idle_ratio
        
        # Termination
        all_jobs_done = (
            self.job_idx >= len(self.df) and
            len(self.pending_jobs) == 0 and
            len(self.running_jobs) == 0
        )
        
        max_jobs_reached = self.jobs_started >= self.max_jobs_per_episode
        timeout = self.current_time >= (90 * 86400)
        
        terminated = all_jobs_done or max_jobs_reached or timeout
        truncated = False
        
        obs = self._get_obs()
        self.step_count += 1
        
        info = {
            'jobs_completed': self.jobs_completed,
            'jobs_started': self.jobs_started,
            'pending_jobs': len(self.pending_jobs),
            'running_jobs': len(self.running_jobs),
            'current_time_days': self.current_time / 86400,
        }
        
        return obs, reward, terminated, truncated, info

    def render(self, mode="human"):
        pass