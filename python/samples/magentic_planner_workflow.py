import asyncio
from agent_framework import MagenticBuilder, ChatMessage, Role, WorkflowOutputEvent
from agent_framework.openai import OpenAIChatClient
from typing import cast

async def main():
    """
    Pattern 5: Magentic (Advanced Orchestration)
    
    This sample shows the 'Magentic' pattern. A central manager 
    dynamically decides which specialist to call, reviews their work, 
    and iterates until the goal is achieved. This is much more 
    powerful than a simple sequential or handoff flow.
    """
    
    chat_client = OpenAIChatClient()

    # 1. Define Specialized Agents
    # We use ChatAgent directly to set descriptions (which the manager uses to decide)
    researcher = chat_client.create_agent(
        name="Researcher",
        description="Extracts specific facts about technology from its memory.",
        instructions="Provide concise, accurate technical facts based on the user's request."
    )

    summarizer = chat_client.create_agent(
        name="Summarizer",
        description="Synthesizes multiple facts into a coherent executive summary.",
        instructions="Create a 3-bullet point executive summary from the information provided by the researcher."
    )

    # 2. Define Magentic Manager
    manager_agent = chat_client.create_agent(
        name="MagenticManager",
        instructions="You are the project lead. Plan the work by calling the Researcher first, then the Summarizer. Review the quality of each step."
    )

    # 3. Build Magentic Workflow
    workflow = (
        MagenticBuilder()
        .participants(researcher=researcher, summarizer=summarizer)
        .with_standard_manager(
            agent=manager_agent,
            max_round_count=5
        )
        .build()
    )

    print("🚀 Starting 'Magentic-Project-Lead' Workflow...")
    print("The manager will coordinate the research and summary steps dynamically.")
    print("-" * 50)
    
    # 4. Run Workflow
    outputs = []
    async for event in workflow.run_stream("Compare Python and Go for high-concurrency microservices."):
        if isinstance(event, WorkflowOutputEvent):
            outputs.append(cast(list[ChatMessage], event.data))
    
    if outputs:
        print("\n===== Magentic Workflow Final Result =====")
        final_msgs = outputs[-1]
        # Find the last manager or summarizer message
        for msg in final_msgs:
            if msg.role == Role.ASSISTANT:
                name = msg.author_name or "assistant"
                print(f"[{name.upper()}]:\n{msg.text}\n")
                print("-" * 30)
    else:
        print("No output received.")

    print("\n✅ Magentic execution complete.")

if __name__ == "__main__":
    asyncio.run(main())
