import asyncio
from agent_framework import HandoffBuilder, ChatMessage, Role, WorkflowOutputEvent
from agent_framework.openai import OpenAIChatClient
from typing import cast

async def main():
    """
    Pattern 4: Handoff (Triage & Specialists)
    
    This sample shows how to build a dynamic routing system.
    A 'triage' agent identifies the user's intent and 'hands off' 
    the conversation to the correct specialist.
    """
    
    chat_client = OpenAIChatClient()

    # 1. Define Participants
    triage = chat_client.create_agent(
        instructions="You are a triage agent. Identify if the user needs help with 'technical' or 'billing' issues and hand off to the right specialist.",
        name="triage"
    )

    tech_support = chat_client.create_agent(
        instructions="You are a senior technical support engineer. Help the user with their tech problem. Start by acknowledging you are the tech lead.",
        name="tech_lead"
    )

    billing_support = chat_client.create_agent(
        instructions="You are a billing specialist. Help the user with their payment or invoice issue. Start by acknowledging you are the billing expert.",
        name="billing_expert"
    )

    # 2. Build Handoff Workflow
    # We define the participants and the coordinator (triage).
    # Then we add potential handoff paths.
    workflow = (
        HandoffBuilder(
            name="customer_support_handoff",
            participants=[triage, tech_support, billing_support]
        )
        .set_coordinator(triage)
        .add_handoff(triage, [tech_support, billing_support])
        # After one handoff and response, we'll stop for this demo.
        .with_interaction_mode("autonomous", autonomous_turn_limit=2)
        .build()
    )

    print("🚀 Starting 'Customer-Support-Handoff' Workflow...")
    print("The triage agent will route your request to a specialist.")
    print("-" * 50)
    
    # 3. Run Workflow
    outputs = []
    async for event in workflow.run_stream("My laptop screen is flickering and I think it's a hardware issue."):
        if isinstance(event, WorkflowOutputEvent):
            outputs.append(cast(list[ChatMessage], event.data))
    
    if outputs:
        print("===== Support Conversation Transcript =====")
        final_msgs = outputs[-1]
        for msg in final_msgs:
            name = msg.author_name or ("assistant" if msg.role == Role.ASSISTANT else "user")
            print(f"[{name.upper()}]:\n{msg.text}\n")
            print("-" * 30)
    else:
        print("No output received.")

    print("\n✅ Handoff execution complete.")

if __name__ == "__main__":
    asyncio.run(main())
