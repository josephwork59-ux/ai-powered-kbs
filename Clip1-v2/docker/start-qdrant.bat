@echo off
echo Starting Qdrant vector database...
docker run -d ^
  --name qdrant-it-kb ^
  -p 6333:6333 ^
  -p 6334:6334 ^
  -v qdrant_storage:/qdrant/storage ^
  qdrant/qdrant:latest

echo Qdrant is starting...
echo Access the dashboard at http://localhost:6333/dashboard
pause





