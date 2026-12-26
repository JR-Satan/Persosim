# PersoSim API configuration
# Copy outside the repository and pass its path with --api-config.
# Export each role's API key and OpenAI-compatible base URL.
# Both evaluator models use the evaluator credentials.

[tested_agent]
api_key_env = "PERSONSIM_AGENT_API_KEY"
base_url_env = "PERSONSIM_AGENT_BASE_URL"

[user_simulator]
api_key_env = "PERSONSIM_SIMULATOR_API_KEY"
base_url_env = "PERSONSIM_SIMULATOR_BASE_URL"

[evaluator]
api_key_env = "PERSONSIM_JUDGE_API_KEY"
base_url_env = "PERSONSIM_JUDGE_BASE_URL"

[embedding]
model = "text-embedding-3-small"
api_key_env = "PERSONSIM_EMBEDDING_API_KEY"
base_url_env = "PERSONSIM_EMBEDDING_BASE_URL"

[memory_agent]
api_key_env = "PERSONSIM_MEMORY_API_KEY"
base_url_env = "PERSONSIM_MEMORY_BASE_URL"
