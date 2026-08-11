#state.py
from typing import Annotated, Any, TypedDict
import operator
from langchain_core.messages import AnyMessage


class TravelState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], operator.add]
    user_id: str
    user_query: str

    trip_constraints: dict[str, Any]
    selected_agents: list[str]
    supervisor_reasoning: str

    subtask_descriptions: dict[str, str]
    execution_plan: dict[str, Any]

    guardrail_blocked: bool


    guardrail_flags: Annotated[list[str], operator.add]

    flight_results: str
    hotel_results: str
    weather_results: str
    budget_results: str
    itinerary: str

    critic_issues_found: bool
    critic_issues: list[str]
    critic_feedback: str
    critic_reasoning: str

    approval_request: str
    human_feedback: str
    approved: bool

    final_response: str

    llm_calls: Annotated[int, operator.add]