import asyncio
from agent_framework import WorkflowBuilder, ChatMessage, Role, WorkflowOutputEvent, RequestInfoEvent, AgentInputRequest, WorkflowContext, executor
from agent_framework._workflows._agent_executor import AgentExecutorResponse
from agent_framework.openai import OpenAIChatClient
from typing import cast, Any

# 1. Define custom logic for the approval step
@executor(id="approval_gate")
async def wait_for_approval(data: AgentExecutorResponse, ctx: WorkflowContext) -> None:
    # This pauses the workflow and requests info from the human.
    response = await ctx.request_info("Please approve this draft (type 'yes' or 'no').", response_type=str)
    print(f"\n[APPROVAL GATE]: Received human response: '{response}'")

async def main():
    """
    Pattern 6: Human-in-the-loop (Interactive Gates)
    """
    chat_client = OpenAIChatClient()

    writer = chat_client.create_agent(
        instructions="You are a blog writer. Write a catchy title for a given topic.",
        name="writer"
    )

    builder = WorkflowBuilder()
    workflow = (
        builder
        .register_agent(lambda: writer, name="writer")
        .register_executor(lambda: wait_for_approval, name="approval_gate")
        .set_start_executor("writer")
        .add_edge("writer", "approval_gate")
        .build()
    )

    print("🚀 Starting 'HITL-Approval' Workflow...")
    print("-" * 50)
    
    # helper to drain events
    async def drain(stream):
        events = []
        async for event in stream:
            events.append(event)
        return events

    # Start
    events = await drain(workflow.run_stream("The benefits of vertical farming."))
    
    # Check for requests
    while True:
        request = next((e for e in events if isinstance(e, RequestInfoEvent)), None)
        if not request:
            break
            
        print("\n🛑 PAUSED: Human approval required.")
        print(f"Message from workflow: {request.data}")
        
        human_input = "yes"
        print(f"(Simulating human input: '{human_input}')")
        
        responses = {request.request_id: human_input}
        events = await drain(workflow.send_responses_streaming(responses))

    # Final Output
    output_event = next((e for e in events if isinstance(e, WorkflowOutputEvent)), None)
    if output_event:
        print("\n✅ WORKFLOW COMPLETE")
        outputs = cast(list[ChatMessage], output_event.data)
        for msg in outputs:
            if msg.role == Role.ASSISTANT:
                name = msg.author_name or "assistant"
                print(f"[{name.upper()}]: {msg.text}")

if __name__ == "__main__":
    asyncio.run(main())
