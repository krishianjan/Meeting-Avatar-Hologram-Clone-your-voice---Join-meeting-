import time
from loguru import logger

from handlers.avatar.liteavatar.liteavatar_worker import LiteAvatarWorker, \
    Tts2FaceConfigModel, Tts2FaceEvent, WorkerStatus


class LiteAvatarWorkerManager:
    
    def __init__(self, concurrent_limit: int, handler_root: str, config: Tts2FaceConfigModel):
        self.cocurrent_limit = concurrent_limit
        self.handler_root = handler_root
        self.config = config
        self.lite_avatar_workers = []
        for _ in range(concurrent_limit):
            worker = LiteAvatarWorker(handler_root, config)
            self.lite_avatar_workers.append(worker)
            # warm-up (JIT compilation on first run) takes ~35-40s on CPU
            logger.info("Waiting for avatar worker process to initialize (up to 90s)...")
            for i in range(90):
                time.sleep(1)
                if not worker._avatar_process.is_alive():
                    logger.error("Avatar worker process died during startup — check /tmp/liteavatar_child_error.txt")
                    break
                if i > 0 and i % 10 == 0:
                    logger.info(f"  Still waiting... ({i}s elapsed)")
    
    def start_worker(self):
        for worker in self.lite_avatar_workers:
            if worker.get_status() == WorkerStatus.IDLE:
                worker.recruit()
                worker.event_in_queue.put_nowait(Tts2FaceEvent.START)
                return worker
        return None
    
    def destroy(self):
        logger.info("destroy LiteAvatarWorkerManager")
        for worker in self.lite_avatar_workers:
            worker.destroy()
