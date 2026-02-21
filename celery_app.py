from celery import Celery
import logging
import os

logger = logging.getLogger(__name__)

REDIS_HOST = os.environ.get('REDIS_HOST', '127.0.0.1')
REDIS_PORT = os.environ.get('REDIS_PORT', '6379')

celery_app = Celery(
    'simple_rag_lc',
    broker=f'redis://{REDIS_HOST}:{REDIS_PORT}/3',   # db3，避免与原版(db0)冲突
    backend=f'redis://{REDIS_HOST}:{REDIS_PORT}/4',  # db4，避免与原版(db1)冲突
    include=['tasks']
)

celery_app.conf.update(
    task_serializer='json',
    accept_content=['json'],
    result_serializer='json',
    timezone='Asia/Shanghai',
    enable_utc=True,

    task_acks_late=True,
    task_reject_on_worker_lost=True,
    task_time_limit=300,
    task_soft_time_limit=240,

    task_default_retry_delay=10,
    task_max_retries=3,

    worker_prefetch_multiplier=1,
    worker_max_tasks_per_child=200,

    # Windows 优化
    worker_pool='solo',
    broker_connection_retry_on_startup=True,
    broker_pool_limit=3,
    result_expires=3600,
    task_ignore_result=False,
    task_track_started=True,
    worker_cancel_long_running_tasks_on_connection_loss=True,
    # 关闭单 Worker 场景不需要的功能（加快启动）
    worker_enable_remote_control=False,
)
