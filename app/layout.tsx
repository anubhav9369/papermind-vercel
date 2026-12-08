import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "PaperMind — Research Paper Q&A",
  description:
    "Upload a PDF research paper, ask anything about it, and get grounded answers with figures — RAG over Pinecone, Gemini 3.5 Flash-Lite.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
