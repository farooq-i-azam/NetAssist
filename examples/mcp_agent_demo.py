"""Stage 2A: a bounded local LLM agent using the existing NetAssist MCP layer."""
# Stage 2A: single agent MCP integration.
# This module is the agent application (also the MCP host). It combines:
#   User -> Python agent -> Ollama HTTP API -> local LLM
#   Python agent -> MCP client -> stdio server -> diagnostic backend
# The LLM proposes actions; Python executes them and feeds back evidence.
# Neither RAG nor LangChain/LangGraph is needed for this demonstration.
# Only comments have been added to the original working implementation.
# Read run() first for the agent loop, then main() for CLI initialization.
#
# Standard library modules: parse CLI options, serialize evidence as JSON,
# and measure wall-clock elapsed time with a monotonic clock.
import argparse
import json
import time

# Third party packages: Ollama is the Python HTTP client for local model
# inference; uvloop provides the asynchronous event loop used in NetAssist.
# The Ollama server is an independent process and must already be running.
import ollama
import uvloop

# Reuse Stage 2's MCP adapter. connect() constructs a client whose async
# context launches a separate server subprocess. call_diagnostic() sends an
# MCP tool request and validates its structured result. ToolCallError is
# our application-level exception for a failed or invalid tool response.
from mcp_layer.client import connect, call_diagnostic, ToolCallError

# 1. Agent instructions (system prompt)
# The system message specifies role, task, constraints and answer style.
# Adjacent Python string literals inside parentheses concatenate into one
# string. These are instructions to the model, not executable safeguards.
# Actual restrictions come from the tool allowlist, budgets, simulation
# backend and Stage 1/2 validation. The prompt asks for simulated evidence;
# a model may still word its final answer too definitively. The caller
# should interpret all observations in this program as simulated.
SYSTEM = (
    'You are a network diagnostic agent. All observations are simulated. '
    'Use the available tools to investigate the user request before diagnosing. '
    'Use only explicitly supplied hostnames or addresses for probes. '
    'Never invent evidence. Distinguish negative observations from execution errors. '
    'Give a concise diagnosis, supporting evidence and any remaining uncertainty. '
    'Recommend read-only next steps. Do not change network settings.'
)
# 2. Execution budgets
# Limit tool-enabled LLM rounds and attempted MCP calls independently.
# A model response can contain several calls. A final tool-free summary
# may add one more LLM request beyond MAX_ROUNDS. MAX_CALLS counts attempts
# sent to MCP (including failures), not rejected names or skipped calls.
MAX_ROUNDS = 3
MAX_CALLS = 6


# 3. Main agent coroutine
# model: installed Ollama model tag; scenario: fixture name; question:
# user's natural-language objective. async def defines a coroutine;
# await suspends it while an I/O operation is pending. We still execute
# model requests and tool calls sequentially, not in parallel.
async def run(model, scenario, question):
    # Create a client for the already-running local Ollama HTTP service.
    # This is not the MCP client; it talks to the generative LLM runtime.
    # The 300 s HTTP timeout accommodates slow CPU inference and model loading.
    # trust_env=False ignores environment-based HTTP proxy configuration.
    llm = ollama.AsyncClient(host='http://127.0.0.1:11434', timeout=300, trust_env=False)
    # Conversation state: start with the system instruction and user request.
    # We append assistant messages and tool responses later. Each new chat
    # request receives this evolving history, so the LLM can see past evidence.
    # This list is temporary working memory, not persistent agent memory.
    messages = [{'role': 'system', 'content': SYSTEM},
                {'role': 'user', 'content': question}]
    # Inference settings chosen for the CPU laptop: low randomness, 4096-token
    # context window, up to 192 generated tokens per request, CPU-only execution.
    # Temperature zero does not guarantee identical answers on every platform.
    # The context budget also includes prompts, tool schemas and returned text.
    options = {'temperature': 0, 'num_ctx': 4096, 'num_predict': 192, 'num_gpu': 0}
    # Measure total elapsed time, including MCP setup, possible model loading,
    # LLM requests, tool execution and cleanup. This is not pure inference time.
    start = time.monotonic()
    # Track the number of MCP diagnostic invocations attempted in this run.
    count = 0
    # 4. Open one MCP connection for the entire user query
    # The default mode of connect() is simulation. The SDK starts the server
    # subprocess on entry and closes it on exit, including on exceptions.
    # One connection is reused for discovery and all subsequent tool calls.
    # Unlike Ollama, the stdio MCP server need not be started separately.
    async with connect(scenario=scenario) as client:
        # Discover actual server capabilities through MCP tools/list. The response
        # contains tool objects with names, descriptions and schemas. This server
        # has six tools; their definitions are not duplicated in the agent.
        # This example uses the returned page (sufficient for NetAssist's six tools).
        discovered = (await client.list_tools()).tools
        # 5. Adapt MCP tool metadata to Ollama's native function-calling format
        # MCP Tool.name        -> function.name
        # MCP Tool.description -> function.description
        # MCP Tool.inputSchema -> function.parameters
        # The JSON Schema is the contract for arguments, not executable Python.
        # Only tools are adapted here; resources and prompts need separate handling.
        tools = []
        for tool in discovered:
            # Convert the SDK's Pydantic object into a dictionary, using serialization
            # aliases (e.g. camelCase field names used by MCP on the wire).
            definition = tool.model_dump(by_alias=True)
            # Read the argument schema. Accept either the protocol alias or Python-style
            # name. Without a schema we cannot faithfully advertise the tool contract.
            schema = definition.get('inputSchema', definition.get('input_schema'))
            if schema is None:
                raise RuntimeError(f'No input schema for {tool.name}')
            # Build a model-facing tool definition. This does not execute the tool or
            # send an MCP request; it only tells the LLM what actions are available.
            tools.append({'type': 'function', 'function': {
                'name': tool.name, 'description': tool.description or '',
                'parameters': schema}})
        # Construct a set of discovered names for runtime validation. A model can
        # propose an unknown tool despite being given a schema; do not dispatch it.
        # This allowlist is separate from the server's live target authorization.
        allowed = {tool.name for tool in discovered}
        print('Model:', model, '\nSimulation:', scenario, flush=True)
        print('Discovered tools:', ', '.join(sorted(allowed)), flush=True)
        # 6. Tool-calling agent loop (action/observation cycle)
        # At each round the LLM can respond with tool calls or final answer text.
        # The loop controls the number of tool-enabled model requests explicitly.
        for round_number in range(1, MAX_ROUNDS + 1):
            print(f'\nLLM round {round_number} ...', flush=True)
            # Send the current history and tool definitions to Ollama /api/chat via
            # its SDK. Native tool calling lets the model return structured function
            # names and arguments. think=False disables extended thinking mode.
            # The result is an assistant message, not yet an executed operation.
            response = await llm.chat(model=model, messages=messages, tools=tools,
                                      think=False, options=options)
            # Preserve the complete assistant message, including any tool call metadata.
            # The next request needs this turn to associate observations with actions.
            messages.append(response.message)
            # No tool_calls (None or empty list) means the model has not requested an
            # action in this round. It may be attempting to finish the task.
            calls = response.message.tool_calls or []
            # 7. Termination condition: model requests no further tools
            # Display the assistant text. Warn if the model answered without gathering
            # any MCP evidence. The warning is not an enforcement of evidence quality.
            if not calls:
                if count == 0:
                    print('WARNING: The model did not request any diagnostic tools.')
                print('\nFinal answer:\n' + (response.message.content or '(empty response)'))
                break
            # 8. Execute requested actions one at a time
            # A response may contain several independent tool calls. Process them
            # sequentially using the same server connection; each gets a tool result.
            for call in calls:
                # Extract the selected tool name and its argument dictionary. For example:
                # name = check_tcp_port; args = {host: example.com, port: 443}.
                # The model proposes these values; the application/server validates them.
                name, args = call.function.name, call.function.arguments
                print(f'\nLLM requests: {name}({json.dumps(args)})', flush=True)
                # Check the requested name and execution budget BEFORE dispatching. For a
                # rejected request, create a local error observation for the model rather
                # than running an arbitrary function or exceeding the diagnostic budget.
                if name not in allowed:
                    evidence = {'status': 'error', 'error': 'Unknown tool'}
                elif count >= MAX_CALLS:
                    evidence = {'status': 'error', 'error': 'Tool-call budget exhausted'}
                else:
                    # Count an attempted invocation even if the server later rejects it.
                    count += 1
                    try:
                        # Actual MCP execution: client helper -> tools/call -> stdio -> server
                        # handler -> simulator -> structured result -> client helper. The LLM has
                        # no direct access to Python functions, the shell or the network here.
                        evidence = await call_diagnostic(client, name, args)
                    # Convert application-level MCP tool failures into feedback for the LLM.
                    # A normal diagnostic status of negative (e.g. TCP refused) is valid
                    # Evidence, not this exception. Transport/HTTP errors outside this catch
                    # can still abort the run; the context manager then performs cleanup.
                    except ToolCallError as exc:
                        evidence = {'status': 'error', 'error': str(exc)}
                # 9. Return the observation to the model
                # Serialize the structured diagnostic dictionary as JSON text for the
                # model-facing message; ensure_ascii=False preserves Unicode characters.
                # The printed trace exposes the actual evidence, not hidden reasoning.
                result = json.dumps(evidence, ensure_ascii=False)
                print('MCP result:', result, flush=True)
                # The role 'tool' labels an observation, and tool_name identifies its source.
                # This message is local conversation state until the next llm.chat call.
                # The model can then interpret it, request another tool or finish.
                messages.append({'role': 'tool', 'tool_name': name, 'content': result})
            # 10. Forced termination when a budget is reached
            # Do not keep requesting actions indefinitely. After the last tool-enabled
            # round or exhausted call budget, ask for a summary of available evidence.
            if count >= MAX_CALLS or round_number == MAX_ROUNDS:
                print('\nDiagnostic budget reached; summarizing evidence.', flush=True)
                messages.append({'role': 'user', 'content':
                    'Summarize only the evidence collected so far. Identify any missing evidence.'})
                # No tools are supplied to this final summarization request. The program
                # does not dispatch more calls from it. This is one additional LLM request
                # and is included in the elapsed-time measurement.
                final = await llm.chat(model=model, messages=messages,
                                       think=False, options=options)
                print('\nFinal answer:\n' + (final.message.content or '(empty response)'))
                break
    # The async context has exited here: SDK connection/server cleanup has run.
    # Print attempted tool count and total duration for classroom evaluation.
    print(f'\nTool calls attempted: {count}; elapsed: {time.monotonic() - start:.1f} s')


# 11. Command-line entry point
# argparse exposes model/scenario selection and a positional user question.
# The model tag is configurable; the default is Gemma, with Qwen as an
# alternative. No live-mode CLI option exists in this teaching demo.
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['gemma4:e4b', 'qwen3:4b-instruct'],
                        default='gemma4:e4b')
    # Select which synthetic network fixture the server will use. The agent
    # system prompt says observations are simulated; the actual fixture is
    # chosen by the caller, not by the LLM.
    parser.add_argument('--scenario', default='dns_failure', choices=[
        'healthy_network', 'dns_failure', 'missing_gateway',
        'disconnected_interface', 'service_unavailable'])
    parser.add_argument('question')
    # Parse and validate CLI options before starting asynchronous execution.
    args = parser.parse_args()
    # Run the coroutine to completion using the installed uvloop event loop.
    # This starts neither an extra generative model nor a separate agent.
    uvloop.run(run(args.model, args.scenario, args.question))


# The main guard runs the CLI only when this file is executed as a script;
# importing the module exposes its functions without starting a session.
if __name__ == '__main__':
    main()
