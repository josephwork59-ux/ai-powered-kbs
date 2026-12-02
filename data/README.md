# IT Knowledge Base Data

## Files

### `sample_it_kb.csv`
A small starter dataset with 16 IT helpdesk articles. Good for initial testing and understanding the data format.

### `diverse_it_kb.csv` 
The production dataset with 46 diverse IT articles covering:
- VPN (general, evening peak, morning rush, authentication, MFA)
- Database (connection pools, timeouts, replicas, indexes)
- Network (latency, congestion, packet loss, QoS)
- Remote Work (home bandwidth, best practices)
- Applications (timeouts, retries, health checks)

**This is the dataset used by the demo** - it has rich metadata for demonstrating hybrid retrieval, reranking and metadata-aware answers.

## Data Format

| Column | Description |
|--------|-------------|
| title | Article title (used for de-duplication) |
| problem | Problem description |
| resolution | Step-by-step resolution |
| system | System category (VPN, Database, Network, etc.) |
| category | Sub-category (Infrastructure, Security, etc.) |
| notes | Additional context |
| priority | Issue priority level |
| tags | Searchable tags |

## Adding Your Own Data

Create a CSV with at least these columns:
- `title` - Unique article identifier
- `problem` - What the user is experiencing  
- `resolution` - How to fix it
- `system` - Which system it relates to
- `category` - Type of issue

The RAG engine will combine these into searchable text and extract metadata for source attribution.

