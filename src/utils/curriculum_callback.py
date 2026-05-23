from ray.rllib.algorithms.callbacks import DefaultCallbacks

CURRICULUM_PHASES = [
    (50,  2000),
    (100, 2500),
    (150,  3000),
    (200, 3500),
]

class CurriculumCallback(DefaultCallbacks):

    def on_train_result(self, *, algorithm, result, **kwargs):
        iteration = result["training_iteration"]

        n_jobs = 2000  # fallback
        for (until_iter, jobs) in CURRICULUM_PHASES:
            if iteration <= until_iter:
                n_jobs = jobs
                break

        def update_env(env):
            env.max_jobs_episode = n_jobs

        algorithm.env_runner_group.foreach_env(update_env)