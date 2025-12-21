# Frontend Setup Guide

## Prerequisites

- Node.js 18 or higher
- npm (comes with Node.js)

## Installation Steps

### 1. Navigate to Frontend Directory

```bash
cd frontend
```

### 2. Install Dependencies

```bash
npm install
```

This will install:
- Next.js 14 (App Router)
- React 18
- TypeScript
- Tailwind CSS

### 3. Verify Backend is Running

Before starting the frontend, ensure the backend is running at http://localhost:8000

```bash
# Test backend
curl http://localhost:8000/
```

### 4. Start Development Server

```bash
npm run dev
```

The application will be available at: **http://localhost:3000**

## Usage

1. Open http://localhost:3000 in your browser
2. Enter a question in the text area (e.g., "How do I fix VPN issues?")
3. Click "Ask Question"
4. View the answer and sources

## Available Scripts

### Development

```bash
npm run dev
```

Starts the development server with hot reload at http://localhost:3000

### Production Build

```bash
npm run build
npm run start
```

Creates an optimized production build and starts the production server.

### Lint

```bash
npm run lint
```

Runs ESLint to check for code issues.

## Project Structure

```
frontend/
├── app/
│   ├── page.tsx          # Main chat interface
│   ├── layout.tsx        # Root layout with metadata
│   └── globals.css       # Global styles (Tailwind)
├── package.json          # Dependencies
├── tsconfig.json         # TypeScript configuration
├── tailwind.config.js    # Tailwind CSS configuration
├── postcss.config.js     # PostCSS configuration
└── next.config.js        # Next.js configuration
```

## Key Features

### 1. Chat Interface

- Clean, modern UI built with Tailwind CSS
- Text area for entering questions
- Submit button with loading state
- Scrollable results area

### 2. Results Display

Each result shows:
- **Question**: The user's original question
- **Answer**: AI-generated response from RAG pipeline
- **Sources**: Cards showing relevant knowledge base items with:
  - Title
  - System (e.g., VPN, MFA)
  - Category (e.g., Remote Access, Security)
  - Snippet (preview of content)

### 3. API Integration

The frontend calls the backend API:

```typescript
fetch('http://localhost:8000/api/query', {
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify({ question })
})
```

## Customization

### Change Backend URL

If your backend is running on a different port, update the fetch URL in `app/page.tsx`:

```typescript
const response = await fetch('http://localhost:YOUR_PORT/api/query', {
  // ...
});
```

### Styling

This project uses Tailwind CSS. Modify `app/globals.css` or component classes to customize the look and feel.

### Add Features

Some ideas to extend the demo:
- Add conversation history persistence
- Implement streaming responses
- Add filters for system/category
- Show relevance scores
- Add feedback buttons (helpful/not helpful)

## Troubleshooting

### Port Already in Use

If port 3000 is already in use:

```bash
# Next.js will automatically try port 3001, 3002, etc.
# Or specify a custom port:
PORT=3001 npm run dev
```

### CORS Errors

If you see CORS errors in the browser console:
1. Verify backend CORS settings in `backend/main.py`
2. Ensure frontend URL is in `allow_origins` list
3. Restart the backend server

### Connection Refused

If frontend can't connect to backend:
1. Verify backend is running: http://localhost:8000
2. Check firewall isn't blocking port 8000
3. Try accessing backend directly in browser

### Build Errors

```bash
# Clear Next.js cache
rm -rf .next

# Reinstall dependencies
rm -rf node_modules package-lock.json
npm install

# Try building again
npm run build
```

### TypeScript Errors

```bash
# Check types
npx tsc --noEmit

# Update TypeScript if needed
npm install typescript@latest
```

## Development Tips

### Hot Reload

Next.js automatically reloads when you save changes to files. No need to restart the server.

### Browser DevTools

Use browser console to:
- View network requests to backend
- Check for JavaScript errors
- Inspect API responses

### Mobile Testing

Test responsive design by:
1. Opening DevTools (F12)
2. Clicking device toggle (Ctrl+Shift+M)
3. Selecting different device sizes

## Production Deployment

For deploying to production:

1. **Build the application:**
   ```bash
   npm run build
   ```

2. **Update API URL:**
   Change hardcoded `localhost:8000` to your production backend URL

3. **Deploy to Vercel (recommended):**
   ```bash
   npm install -g vercel
   vercel
   ```

4. **Or deploy to any Node.js hosting:**
   - Upload the entire project
   - Run `npm install`
   - Run `npm run build`
   - Run `npm run start`

## Next Steps

- Experiment with different questions
- Review the code to understand how RAG responses are rendered
- Try modifying the UI to match your preferences
- Add new features as learning exercises





