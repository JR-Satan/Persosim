# PersoSim API configuration template
#
# See the root README.md, "API configuration", for the Lifelong/Scaling roles,
# model identities, route bindings, and native memory-update caveats.
#
# Copy to a protected directory outside the source checkout, then select it
# through PERSOSIM_LLM_CONFIG_DIR or an explicit --api-config path. Give the
# private file mode 0600. Keep credentials in the named environment variables;
# leave the literal fields empty in this template.
#
# Campaigns use key_01..key_05; set the named variables to authorized credentials.
# Native memory routes are independent of the tested-agent route. Post-hoc
# judging keeps its pinned model/voting policy and uses the deepseek route.

[chatanywhere_pool]
base_url = ""
base_url_env = "OPENAI_BASE_URL"
key_01 = ""
key_01_env = "PERSONSIM_RELAY_KEY_01"
key_02 = ""
key_02_env = "PERSONSIM_RELAY_KEY_02"
key_03 = ""
key_03_env = "PERSONSIM_RELAY_KEY_03"
key_04 = ""
key_04_env = "PERSONSIM_RELAY_KEY_04"
key_05 = ""
key_05_env = "PERSONSIM_RELAY_KEY_05"

[deepseek]
base_url = ""
base_url_env = "PERSONSIM_JUDGE_BASE_URL"
api_key = ""
api_key_env = "PERSONSIM_JUDGE_API_KEY"

[generation]
model = "gpt-4o-mini"
base_url = ""
base_url_env = "OPENAI_BASE_URL"
api_key = ""
api_key_env = "OPENAI_API_KEY"

[user_simulator]
# Optional native-only route override; falls back to chatanywhere_pool.
# Role-model selection is documented in the root README, not inferred from this route.
base_url = ""
base_url_env = "PERSONSIM_SIMULATOR_BASE_URL"
api_key = ""
api_key_env = "PERSONSIM_SIMULATOR_API_KEY"

[embedding]
model = "text-embedding-3-small"
base_url = ""
base_url_env = "PERSONSIM_EMBEDDING_BASE_URL"
api_key = ""
api_key_env = "PERSONSIM_EMBEDDING_API_KEY"
timeout_seconds = 90
max_retries = 4

[memory_agent]
# Route only. The vendor llm_model is bound by the adapter/release identity;
# see the root README. Do not assume that a model field here changes vendor calls.
base_url = ""
base_url_env = "PERSONSIM_MEMORY_BASE_URL"
api_key = ""
api_key_env = "PERSONSIM_MEMORY_API_KEY"
