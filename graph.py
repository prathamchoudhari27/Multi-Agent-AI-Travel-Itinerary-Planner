# graph.py
import psycopg

from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph

from agents import (
    budget_agent,
    critic_agent,
    final_response_agent,
    flight_agent,
    hotel_agent,
    human_approval_agent,
    itinerary_critic_revision_agent,
    itinerary_revision_agent,
    itinerary_agent,
    supervisor_agent,
    weather_agent,
)

from config import DATABASE_URL
from state import TravelState


AGENT_ORDER = [
    "flight_agent",
    "hotel_agent",
    "weather_agent",
    "budget_agent",
    "itinerary_agent",
]

PARALLEL_AGENTS = [
    "flight_agent",
    "hotel_agent",
    "weather_agent",
]



ROUTE_MAP = {
    "flight_agent": "flight_agent",
    "hotel_agent": "hotel_agent",
    "weather_agent": "weather_agent",
    "budget_agent": "budget_agent",
    "itinerary_agent": "itinerary_agent",
    "blocked": END,
}

POST_PARALLEL_ROUTE_MAP = {
    "budget_agent": "budget_agent",
    "itinerary_agent": "itinerary_agent",
}


def _selected_agents(state: TravelState) -> list[str]:
    """
    Keeps supervisor order consistent with AGENT_ORDER.
    """

    selected = state.get("selected_agents", [])

    if not selected:
        return []

    return [
        agent
        for agent in AGENT_ORDER
        if agent in selected
    ]


def _post_parallel_target(state: TravelState) -> str:
    """
    Where to go after the flight/hotel/weather trio finishes (or is
    skipped because none were selected). itinerary_agent always runs
    eventually — matches original fallback behavior.
    """

    selected = state.get("selected_agents") or []

    if "budget_agent" in selected:
        return "budget_agent"

    return "itinerary_agent"



def route_from_supervisor(state: TravelState):
    """
    NEW: if the guardrail blocked this request (state["guardrail_blocked"]),
    route straight to END — nothing downstream should run against a
    rejected request. Otherwise, fan out to every selected agent among
    {flight_agent, hotel_agent, weather_agent} IN PARALLEL by returning a
    list of node names.
    """

    if state.get("guardrail_blocked", False):
        return ["blocked"]

    selected = _selected_agents(state)

    parallel_targets = [
        agent for agent in selected if agent in PARALLEL_AGENTS
    ]

    if parallel_targets:
        return parallel_targets

    return [_post_parallel_target(state)]



def route_after_parallel_agent(state: TravelState) -> str:
    """
    Shared routing function attached to each of flight_agent, hotel_agent,
    and weather_agent's outgoing edges.
    """

    return _post_parallel_target(state)



def approval_router(state: TravelState):

    """
    Human approval decision.
    """

    if state.get("approved", False):
        return "final_response"

    return "itinerary_revision"



def critic_router(state: TravelState):
    """
    After the automated critic review: if issues were found, send the
    itinerary for exactly one refinement cycle before the human ever sees
    it. Otherwise go straight to human approval.
    """

    if state.get("critic_issues_found", False):
        return "itinerary_critic_revision"

    return "human_approval"



def build_graph():

    graph = StateGraph(TravelState)


   

    graph.add_node(
        "supervisor",
        supervisor_agent
    )

    graph.add_node(
        "flight_agent",
        flight_agent
    )

    graph.add_node(
        "hotel_agent",
        hotel_agent
    )

    graph.add_node(
        "weather_agent",
        weather_agent
    )

    graph.add_node(
        "budget_agent",
        budget_agent
    )

    graph.add_node(
        "itinerary_agent",
        itinerary_agent
    )

    graph.add_node(
        "critic_agent",
        critic_agent
    )

    graph.add_node(
        "itinerary_critic_revision",
        itinerary_critic_revision_agent
    )

    graph.add_node(
        "human_approval",
        human_approval_agent
    )

    graph.add_node(
        "itinerary_revision",
        itinerary_revision_agent
    )

    graph.add_node(
        "final_response",
        final_response_agent
    )




    graph.add_edge(
        START,
        "supervisor"
    )


 

    graph.add_conditional_edges(
        "supervisor",
        route_from_supervisor,
        ROUTE_MAP,
    )




    graph.add_conditional_edges(
        "flight_agent",
        route_after_parallel_agent,
        POST_PARALLEL_ROUTE_MAP,
    )

    graph.add_conditional_edges(
        "hotel_agent",
        route_after_parallel_agent,
        POST_PARALLEL_ROUTE_MAP,
    )

    graph.add_conditional_edges(
        "weather_agent",
        route_after_parallel_agent,
        POST_PARALLEL_ROUTE_MAP,
    )


    graph.add_edge(
        "budget_agent",
        "itinerary_agent"
    )


    graph.add_edge(
        "itinerary_agent",
        "critic_agent"
    )



    graph.add_conditional_edges(
        "critic_agent",
        critic_router,
        {
            "itinerary_critic_revision": "itinerary_critic_revision",
            "human_approval": "human_approval",
        },
    )


    graph.add_edge(
        "itinerary_critic_revision",
        "human_approval"
    )


    graph.add_conditional_edges(
        "human_approval",
        approval_router,
        {
            "final_response": "final_response",
            "itinerary_revision": "itinerary_revision",
        },
    )




    graph.add_edge(
        "itinerary_revision",
        "human_approval"
    )


   

    graph.add_edge(
        "final_response",
        END
    )




    if DATABASE_URL:

        conn = psycopg.connect(
            DATABASE_URL
        )

        checkpointer = PostgresSaver(conn)

        checkpointer.setup()

        return graph.compile(
            checkpointer=checkpointer
        )


    return graph.compile()



app = build_graph()