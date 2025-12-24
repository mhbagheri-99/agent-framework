import asyncio
from agent_framework import GroupChatBuilder, ChatMessage, Role, WorkflowOutputEvent
from agent_framework.openai import OpenAIChatClient
from typing import cast

async def main():
    """
    Pattern 3: Group Chat (Multi-agent Discussion)
    
    This sample shows how to build an open-ended discussion between multiple agents.
    We use a 'manager' agent to decide who should speak next in each turn.
    """
    
    chat_client = OpenAIChatClient()

    # 1. Define Participants
    philosopher = chat_client.create_agent(
        instructions="You are a Stoic philosopher. View everything through the lens of logic and virtue. Keep replies concise.",
        name="stoic"
    )

    optimist = chat_client.create_agent(
        instructions="You are a relentless optimist. Find the silver lining in every situation. Keep replies concise.",
        name="optimist"
    )

    # 2. Define Manager
    manager = chat_client.create_agent(
        instructions="You are a group chat moderator. Analyze the conversation and pick the most appropriate next speaker from the participants.",
        name="moderator"
    )

    # 3. Build Group Chat Workflow
    # We use a termination condition to stop after 4 assistant turns.
    workflow = (
        GroupChatBuilder()
        .participants([philosopher, optimist])
        .set_manager(manager)
        .with_termination_condition(lambda messages: sum(1 for msg in messages if msg.role == Role.ASSISTANT) >= 4)
        .build()
    )

    print("🚀 Starting 'Philosophical-Group-Chat' Workflow...")
    print("A Stoic and an Optimist will discuss a challenging situation.")
    print("-" * 50)
    
    # 4. Run Workflow
    outputs = []
    async for event in workflow.run_stream("The internet has gone down globally for 24 hours."):
        if isinstance(event, WorkflowOutputEvent):
            outputs.append(cast(list[ChatMessage], event.data))
    
    if outputs:
        print("===== Group Chat Transcript =====")
        final_msgs = outputs[-1]
        for msg in final_msgs:
            name = msg.author_name or ("assistant" if msg.role == Role.ASSISTANT else "user")
            print(f"[{name.upper()}]:\n{msg.text}\n")
            print("-" * 30)
    else:
        print("No output received.")

    print("\n✅ Group Chat execution complete.")

if __name__ == "__main__":
    asyncio.run(main())
