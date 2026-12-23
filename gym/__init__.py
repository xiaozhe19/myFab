"""myFab 的强化学习环境。

用法（CPython，torch 环境，在项目根目录）::

    from gym.env import FabEnv
    env = FabEnv()

这里故意不 import env：仿真子进程（PyPy）也会加载本包，而 PyPy 里没有 gymnasium。
"""
