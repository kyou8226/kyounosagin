from setuptools import setup, find_packages

setup(
    name="sagin_unp",  # 项目名称（可自定义）
    version="0.1",     # 版本号
    packages=find_packages(),  # 自动发现所有包含 __init__.py 的包（RL、LLM 等）
    # 可选：如果有依赖库，在这里声明
    install_requires=[
        # 例如：'numpy>=1.21.0', 'torch>=1.10.0'
    ],
    # 可选：声明项目的入口脚本（如果需要）
    # entry_points={
    #     'console_scripts': [
    #         'run_agent = LLM.main_agent:main',  # 假设 main_agent.py 有 main 函数
    #     ],
    # },
)