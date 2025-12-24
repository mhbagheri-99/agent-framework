import asyncio
from agent_framework import ConcurrentBuilder, ChatMessage, Role, WorkflowOutputEvent
from agent_framework.openai import OpenAIChatClient
from typing import cast

async def main():
    """
    Pattern 2: Parallel Execution (Fan-out/Fan-in)
    
    This sample shows how to run multiple agents concurrently.
    We 'fan-out' the prompt to two specialized agents, and 'fan-in' their 
    replies into a single aggregated conversation.
    """
    
    chat_client = OpenAIChatClient()

    # 1. Define Specialized Agents
    historian = chat_client.create_agent(
        instructions="You are a historian. Provide a brief (2-sentence) historical context for the user's topic.",
        name="historian"
    )

    visionary = chat_client.create_agent(
        instructions="You are a future visionary. Provide a brief (2-sentence) future prediction for the user's topic.",
        name="visionary"
    )

    # 2. Build Parallel Workflow
    # The ConcurrentBuilder runs all participants in parallel.
    # By default, it aggregates their results into a list of ChatMessages.
    workflow = ConcurrentBuilder().participants([historian, visionary]).build()

    print("🚀 Starting 'Parallel-Research' Workflow...")
    print("This will call both agents at the same time and aggregate their output.")
    print("-" * 50)
    
    # 3. Run Workflow
    outputs = []
    # We use run_stream to see progress, but for concurrency, the builder 
    # yields the final aggregated output via WorkflowOutputEvent.
    async for event in workflow.run_stream("The future of electric aviation."):
        if isinstance(event, WorkflowOutputEvent):
            # The data here is a list of ChatMessages from all parallel agents
            outputs.append(cast(list[ChatMessage], event.data))
    
    if outputs:
        print("===== Aggregated Research Result =====")
        # The last output contains the final combined conversation
        final_msgs = outputs[-1]
        for msg in final_msgs:
            name = msg.author_name or ("assistant" if msg.role == Role.ASSISTANT else "user")
            # Filter to show only the agent responses (assistant role)
            if msg.role == Role.ASSISTANT:
                print(f"[{name.upper()}]:\n{msg.text}\n")
    else:
        print("No output received.")

    print("\n✅ Parallel execution complete.")

if __name__ == "__main__":
    asyncio.run(main())
