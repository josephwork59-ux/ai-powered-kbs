# IT Knowledge Base Data

## Dataset Instructions

This folder should contain the IT Knowledge Base CSV file for the RAG demo.

### Recommended Dataset

**"Synthetic IT-Related Knowledge Items"** from Kaggle

📥 Download from: https://www.kaggle.com/datasets/[search for "synthetic it knowledge items"]

### Why This Dataset?

- Each row represents a knowledge item (problem + resolution + notes)
- Mimics Fortune 500 IT knowledge base scenarios:
  - VPN issues
  - MFA setup
  - Laptop configuration
  - SaaS access problems
  - Network troubleshooting
  - And more...
- Rich metadata (category, system, priority, tags)
- Synthetic data (no PII concerns)
- Perfect for RAG demonstrations

### Setup

1. Download the CSV file from Kaggle
2. Place it in this folder as `it_kb.csv`
3. The backend will automatically load it on startup

### Expected CSV Structure

The CSV should contain columns such as:
- `title` - Title of the knowledge item
- `problem` or `description` - Description of the issue
- `resolution` or `steps` - How to resolve the issue
- `notes` - Additional information
- `system` - Related system (VPN, MFA, etc.)
- `category` - Category (Access, Network, etc.)
- `priority` - Priority level (optional)
- `tags` - Related tags (optional)

**Note:** The backend is flexible and will adapt to similar column names.

### Sample Data (for testing)

If you don't have the dataset yet, you can create a simple `it_kb.csv` with this structure:

```csv
title,problem,resolution,system,category,notes
VPN Connection Timeout,Users experience timeout when connecting to VPN,Check firewall settings and ensure VPN ports are open. Restart VPN service if needed.,VPN,Remote Access,Common issue during peak hours
MFA Setup Issue,Cannot complete MFA setup on mobile device,Clear app cache and reinstall authenticator app. Re-scan QR code.,MFA,Security,Ensure device time is synced
```





