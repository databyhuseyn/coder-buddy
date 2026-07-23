from dotenv import load_dotenv
import os
from langchain_openrouter import ChatOpenRouter
from langgraph.graph import StateGraph
from langchain.agents.factory import create_agent
from langgraph.constants import END

from prompts import *
from states import *
from tools import *

load_dotenv()

API_KEY = os.getenv('OPENROUTER_KEY')

llm = ChatOpenRouter(model="openai/gpt-5.6-sol",
                     api_key=API_KEY)

def planner_agent(state: dict) -> dict:
    user_prompt = state['user_prompt']
    resp = llm.with_structured_output(Plan).invoke(
        planner_prompt(user_prompt)
    )

    if resp is None:
        raise ValueError("Planner module didn't return valid output")   

    return {'plan': resp}

def architect_agent(state: dict) -> dict:
    plan: Plan = state['plan']
    resp = llm.with_structured_output(TaskPlan).invoke(architect_prompt(plan))

    if resp is None:
        raise ValueError("Architect module didn't return valid output")   

    resp.plan = plan
    return {'task_plan': resp}

def coder_agent(state: dict) -> dict:
    coder_state : CoderState = state.get("coder_state")
    if coder_state is None:
        coder_state = CoderState(task_plan=state['task_plan'], current_step_idx=0)

    steps = coder_state.task_plan.implementation_steps
    if coder_state.current_step_idx >= len(steps):
        return {"coder_state": coder_state, "status": "DONE"}

    current_task = steps[coder_state.current_step_idx]
    existing_content = read_file.run(current_task.filepath)

    system_prompt = coder_system_prompt()
    user_prompt = (
        f"Task: {current_task.task_description}\n"
        f"File: {current_task.filepath}\n"
        f"Existing content: \n{existing_content}\n"
        "Use write_file(path, content) to save your modification"
    )

    coder_tools = [read_file, write_file, list_files, get_current_directory]

    react_agent = create_agent(
        model=llm,
        tools=coder_tools,
        system_prompt=system_prompt
    )

    react_agent.invoke({
        "messages":[
            {"role":"system", "content": system_prompt},
            {"role":"user", "content": user_prompt},
        ]
    })

    coder_state.current_step_idx += 1
    return {'coder_state': coder_state}


user_prompt = "Create fully functional calculator with iOS style using React Native"

graph = StateGraph(dict)
graph.add_node('planner', planner_agent)
graph.add_node('architect', architect_agent)
graph.add_node('coder', coder_agent)

graph.add_edge('planner', 'architect')
graph.add_edge('architect', 'coder')
graph.add_conditional_edges(
    'coder',
    lambda s: "END" if s.get('status') == "DONE" else 'coder',
    {"END": END, "coder":"coder"}
)

graph.set_entry_point('planner')

agent = graph.compile()

if __name__ == "__main__":
    result = agent.invoke(
        {"user_prompt": user_prompt},
        {"recursion_limit": 100}
    )

    print('Final State: ', result)


# print(resp)
