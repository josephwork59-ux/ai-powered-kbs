import './globals.css'
import type { Metadata } from 'next'

export const metadata: Metadata = {
  title: 'IT Knowledge Base RAG Assistant',
  description: 'AI-powered IT support assistant using RAG',
}

export default function RootLayout({
  children,
}: {
  children: React.ReactNode
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  )
}





