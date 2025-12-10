from agent_core import AgentCore

if __name__ == "__main__":
    agent = AgentCore()
    test_tasks = [
        {"id": 1, "priority": 1, "src": "SAT1", "dst": "GS1"},
        {"id": 2, "priority": 2, "src": "SAT3", "dst": "GS1"},
    ]
    result = agent.run_agent_sync(test_tasks)
    print(result)
