from pathlib import Path
from prefect.client.schemas.schedules import CronSchedule
from prefect import flow
from prefect.client.orchestration import PrefectClient

PROJECT_DIR = Path(__file__).resolve().parent

# Compatibilite Prefect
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

# Compatibilite Prefect : correction des parametres deployments
_original_read_deployments = PrefectClient.read_deployments


async def patched_read_deployments(
    self,
    *args,
    **kwargs,
):
    kwargs["limit"] = 100 if kwargs.get("limit") is None else kwargs["limit"]
    kwargs["sort"] = "CREATED_DESC" if kwargs.get("sort") is None else kwargs["sort"]

    return await _original_read_deployments(
        self,
        *args,
        **kwargs,
    )


PrefectClient.read_deployments = patched_read_deployments


def create_deployment(entrypoint, name, cron=None, tags=None):

    deployed_flow = flow.from_source(
        source=str(PROJECT_DIR),
        entrypoint=entrypoint,
    )

    schedules = []

    if cron:
        schedules.append(
            CronSchedule(
                cron=cron,
                timezone="Africa/Tunis",
            )
        )

    deployed_flow.deploy(
        name=name,
        work_pool_name="my-process-pool",
        schedules=schedules,
        job_variables={"working_dir": str(PROJECT_DIR)},
        tags=tags or ["mlops"],
    )


# ALL : tous les jours a 02h
create_deployment(
    "pipeline_prefect.py:all_flow",
    "pipeline-all",
    cron="0 2 * * *",
    tags=["full-pipeline", "mlops"],
)

# TRAIN : chaque lundi a 03h
create_deployment(
    "pipeline_prefect.py:train_flow",
    "pipeline-train",
    cron="0 3 * * 1",
    tags=["training", "mlops"],
)

# EVALUATE : lancement manuel
create_deployment(
    "pipeline_prefect.py:evaluate_flow",
    "pipeline-evaluate",
    tags=["evaluation", "mlops"],
)

# CODE : lancement manuel
create_deployment(
    "pipeline_prefect.py:code_flow",
    "pipeline-code",
    tags=["quality", "mlops"],
)
# INSTALL : lancement manuel
create_deployment(
    "pipeline_prefect.py:install_flow",
    "pipeline-install",
    tags=["installation", "mlops"],
)

# CLEAN : lancement manuel
create_deployment(
    "pipeline_prefect.py:clean_flow",
    "pipeline-clean",
    tags=["cleaning", "mlops"],
)

# PREDICT : toutes les heures
create_deployment(
    "pipeline_prefect.py:predict_flow",
    "pipeline-predict",
    cron="0 * * * *",
    tags=["prediction", "mlops"],
)
print("All deployments created successfully!")
