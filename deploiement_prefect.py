
from pathlib import Path

from prefect.client.orchestration import PrefectClient

PROJECT_DIR = Path(__file__).resolve().parent


_original_read_workers = PrefectClient.read_workers_for_work_pool

async def patched_read_workers(
    self,
    work_pool_name,
    worker_filter=None,
    offset=0,
    limit=100,
):
    return await _original_read_workers(
        self,
        work_pool_name,
        worker_filter=worker_filter,
        offset=0 if offset is None else offset,
        limit=100 if limit is None else limit,
    )

PrefectClient.read_workers_for_work_pool = patched_read_workers

print("Prefect client patched successfully!")

# Deployment 1 : ALL
all_flow = all_flow_source = None

from prefect import flow

all_flow = flow.from_source(
    source=str(PROJECT_DIR),
    entrypoint="pipeline_prefect.py:all_flow",
)

all_flow.deploy(
    name="pipeline-all",
    work_pool_name="my-process-pool",
    cron="0 2 * * *",
    job_variables={"working_dir": str(PROJECT_DIR)},
    tags=["full-pipeline", "mlops"],
)

# Deployment 2 : TRAIN
train_flow = flow.from_source(
    source=str(PROJECT_DIR),
    entrypoint="pipeline_prefect.py:train_flow",
)

train_flow.deploy(
    name="pipeline-train",
    work_pool_name="my-process-pool",
    cron="0 2 * * *",
    job_variables={"working_dir": str(PROJECT_DIR)},
    tags=["training", "mlops"],
)

# Deployment 3 : EVALUATE
evaluate_flow = flow.from_source(
    source=str(PROJECT_DIR),
    entrypoint="pipeline_prefect.py:evaluate_flow",
)

evaluate_flow.deploy(
    name="pipeline-evaluate",
    work_pool_name="my-process-pool",
    cron="0 2 * * *",
    job_variables={"working_dir": str(PROJECT_DIR)},
    tags=["evaluation", "mlops"],
)

print("All deployments created successfully!")
