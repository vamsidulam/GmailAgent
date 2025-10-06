import streamlit as st
import asyncio
import os
import json
import nest_asyncio
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_mcp_adapters.client import MultiServerMCPClient

# Allow nested event loops (important for Streamlit + asyncio)
nest_asyncio.apply()

load_dotenv()

# Initialize Groq client
groq_client = ChatGroq(
    model="llama-3.1-8b-instant",
    api_key=os.getenv("GROQ_API_KEY")
)

st.set_page_config(page_title="Gmail Agent", page_icon="📧")
st.title("Gmail Agent")

# Initialize MCP client once
if "client" not in st.session_state:
    st.session_state.client = MultiServerMCPClient(
        {
            "gmail": {
                "command": "npx",
                "args": ["@gongrzhe/server-gmail-autoauth-mcp"],
                "transport": "stdio",
                "env": {"LOG_LEVEL": "error"}
            }
        }
    )
    try:
        st.session_state.tools = asyncio.run(st.session_state.client.get_tools())
    except Exception as e:
        st.error(f"Failed to load Gmail tools: {e}")
        st.session_state.tools = []


async def call_tool(tool_name, params=None):
    params = params or {}
    tool = next(t for t in st.session_state.tools if t.name == tool_name)
    return await tool.ainvoke(params)


async def run_agent(user_message):
    tools_list = ', '.join([t.name for t in st.session_state.tools])
    
    # Prompt LLM: always output JSON
    prompt = f"""
You are an AI assistant. You have access to Gmail tools: {tools_list}.
- If the user wants to perform a Gmail action, output ONLY valid JSON:
  {{"tool": "tool_name", "params": {{...}}}}
- If the user is just chatting, output JSON:
  {{"tool": null, "response": "friendly reply"}}

User input: "{user_message}"
"""

    try:
        response = groq_client.invoke(prompt)

        # Extract proper text from Groq response
        if hasattr(response, "content") and response.content:
            if isinstance(response.content, list):
                text = "".join([c.text for c in response.content if hasattr(c, "text")])
            else:
                text = str(response.content)
        else:
            text = ""

        # Parse JSON safely
        start = text.find("{")
        end = text.rfind("}") + 1
        if start != -1 and end != -1:
            try:
                tool_json = json.loads(text[start:end])
            except json.JSONDecodeError:
                tool_json = {"tool": None, "response": text.strip()}
        else:
            tool_json = {"tool": None, "response": text.strip()}

    except Exception as e:
        tool_json = {"tool": None, "response": f"Sorry, I didn't understand that. {str(e)}"}

    # If no tool → just return chat response
    if tool_json.get("tool") is None:
        return tool_json.get("response")

    # Otherwise, run the requested MCP tool
    try:
        tool_name = tool_json["tool"]
        params = tool_json.get("params", {})

        # Normalize params for Gmail tools
        if tool_name in ["send_email", "draft_email"] and "to" in params:
            if isinstance(params["to"], str):
                params["to"] = [params["to"]]

        if tool_name == "search_emails":
            params.setdefault("query", "in:inbox")
            max_results = params.get("max_results", 5)
            params["max_results"] = int(max_results)

        result = await call_tool(tool_name, params)

        # Format email search results
        if tool_name == "search_emails" and isinstance(result, list):
            emails_formatted = []
            for msg in result:
                if isinstance(msg, dict):
                    sender = msg.get("from", "Unknown sender")
                    subject = msg.get("subject", "No subject")
                    snippet = msg.get("snippet", "")
                    emails_formatted.append(f"**From:** {sender}  \n**Subject:** {subject}  \n{snippet}\n---")
            return "\n".join(emails_formatted)

        return result if isinstance(result, str) else "[Action completed successfully]"
    except Exception as e:
        return f"Error performing action: {str(e)}"


# Streamlit input
user_input = st.text_input("Type your message here:")

if user_input:
    result = asyncio.run(run_agent(user_input))
    st.markdown(f"**You:** {user_input}")
    st.markdown(f"**Bot:** {result}")
