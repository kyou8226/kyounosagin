# LLM/async_executor.py
import threading
import asyncio
from concurrent.futures import Future

class AsyncExecutor:
    """
    管理后台 Event Loop 的执行器。
    主线程通过 submit(coro) 安全地将异步任务推送到后台执行。
    """
    def __init__(self):
        self.loop = None
        self.thread = None
        self._is_running = threading.Event()
        
    def _run_in_thread(self):
        # 1. 创建 Event Loop 并绑定到当前线程
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        
        # 2. 标记 Loop 已启动，并永久运行
        self._is_running.set()
        # run_forever() 会阻塞此线程，直到 loop.stop() 被调用
        self.loop.run_forever() 

    def start(self):
        """启动后台线程和 Event Loop。"""
        if self.thread and self.thread.is_alive():
            return
        
        self.thread = threading.Thread(target=self._run_in_thread, daemon=True)
        self.thread.start()
        
        # 等待 Loop 实际开始运行
        self._is_running.wait()
        print(f"Async Executor 线程启动成功: {self.thread.name}")

    def stop(self):
        """停止 Event Loop 并关闭后台线程。"""
        if self.loop and self.loop.is_running():
            # 安全地停止 Event Loop
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.thread.join()
            print(f"Async Executor 线程已关闭: {self.thread.name}")
            
    def submit(self, coro):
        """
        [核心方法] 从同步线程提交一个协程 (coroutine) 到异步 Loop 中执行，并阻塞等待结果。
        """
        if not self.loop:
            raise RuntimeError("AsyncExecutor 未启动或 Event Loop 不可用。")
            
        # 使用 run_coroutine_threadsafe 将任务安全推送到后台 Loop
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        
        # 阻塞主线程，直到协程执行完毕并返回结果
        return future.result() 

# 在模块级别创建并启动一个全局实例
global_executor = AsyncExecutor() 
global_executor.start()