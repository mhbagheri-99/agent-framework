import asyncio
import os
from agent_framework import SequentialBuilder, ChatMessage, Role
from agent_framework.openai import OpenAIChatClient

async def main():
    """
    A simple sequential workflow using OpenAI.
    1. A 'comedian' agent writes a joke.
    2. A 'critic' agent reviews it.
    The SequentialBuilder automatically handles the context passing between them.
    """
    
    # 1. Setup Client (inherits API key from .env automatically via Pydantic settings)
    chat_client = OpenAIChatClient()

    # 2. Define Agents
    writer = chat_client.create_agent(
        instructions="You are a stand-up comedian. Write a short, clean one-liner joke about programming.",
        name="comedian"
    )

    reviewer = chat_client.create_agent(
        instructions="You are a joke critic. Rate the joke on a scale of 1-10 and explain why it's funny (or not). Be concise.",
        name="critic"
    )

    # 3. Build Workflow
    # The SequentialBuilder chains the participants such that the output of one is part of the context for the next.
    workflow = SequentialBuilder().participants([writer, reviewer]).build()

    # 4. Run Workflow
    print("🚀 Starting 'Joke-Review' Sequential Workflow...")
    print("-" * 50)
    
    # We pass the initial user prompt as the starting context.
    events = await workflow.run("Write a joke about Python.")
    
    # Extract the final output (which is the combined conversation history)
    outputs = events.get_outputs()
    if outputs:
        conversation = outputs[0]
        for msg in conversation:
            name = msg.author_name or ("assistant" if msg.role == Role.ASSISTANT else "user")
            print(f"[{name.upper()}]:\n{msg.text}\n")
            print("-" * 30)
    else:
        print("No output received from workflow.")

    print("\n✅ Workflow execution complete.")

if __name__ == "__main__":
    asyncio.run(main())
