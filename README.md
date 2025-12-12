# Hybrid RAG Backend

Simple, scalable Hybrid RAG using **Azure AI Search** and **Azure OpenAI** with **Microsoft Agent Framework**.

## Features

- 🔍 **Hybrid Search**: Keyword + Vector search for better retrieval
- 🤖 **Agent Framework**: Microsoft Agent Framework for intelligent responses
- 🔐 **Managed Identity**: Keyless authentication to Azure services
- 👥 **Multi-user**: Session management for concurrent users
- 📈 **Scalable**: Ready for horizontal scaling

## Setup

### 1. Install Dependencies
```bash
pip install agent-framework-azure-ai --pre
pip install -r requirements.txt
```

### 2. Configure Environment
```bash
cp .env.example .env
# Edit .env with your Azure endpoints
```

### 3. Authenticate
```bash
az login
```

### 4. Run
```bash
python main.py
```

API available at: http://localhost:8000

## API Endpoints

### Chat (with history)
```bash
POST /chat
{
  "query": "What is RAG?",
  "session_id": "optional-uuid"  # Omit for new session
}
```

### Chat (streaming)
```bash
POST /chat/stream
{
  "query": "Explain hybrid search",
  "session_id": "optional-uuid"
}
```

### Clear Session
```bash
DELETE /session/{session_id}
```

## Architecture

```
User Request → FastAPI
    ↓
Session Manager (in-memory, 30min TTL)
    ↓
Orchestrator → Hybrid Search (Azure AI Search)
    ↓           ↓
    ↓         Context
    ↓           ↓
    └─────→ Agent Framework → Azure OpenAI
                ↓
            Response
```

## Production Recommendations

### For Higher Scale:
1. **Redis Cache**: Replace in-memory session store with Redis
   - Uncomment `redis` in requirements.txt
   - Set `REDIS_HOST` in .env
   - Modify `session_manager.py` to use Redis

2. **Azure Key Vault**: Store secrets in Key Vault instead of .env
   - Uncomment `azure-keyvault-secrets` in requirements.txt
   - Set `AZURE_KEY_VAULT_URL` in .env
   - Fetch secrets at startup

3. **Scaling**:
   - Deploy to Azure App Service with auto-scaling
   - Use Application Insights for monitoring
   - Enable managed identity on App Service

## Required Azure Roles

Assign to your managed identity:
- **Cognitive Services OpenAI User** (Azure OpenAI)
- **Search Index Data Reader** (Azure AI Search)

```bash
# Example role assignment
az role assignment create \
  --role "Cognitive Services OpenAI User" \
  --assignee <principal-id> \
  --scope <openai-resource-id>
```

## Customization

**Search behavior**: Edit `_hybrid_search()` in `orchestrator.py`
**Session TTL**: Change `ttl_minutes` in `session_manager.py`
**Agent instructions**: Modify `instructions` in `orchestrator.py`

## Notes

- Session store is in-memory (use Redis for production)
- Secrets in .env (use Key Vault for production)
- Adjust vector field names in orchestrator to match your index schema
