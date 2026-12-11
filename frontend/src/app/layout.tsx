import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "SAAR v3 | Agentic Multimodal & Graph RAG",
  description: "Enterprise Knowledge Assistant with Hybrid Search, Extended Thinking, and Knowledge Graph Explorer",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className="min-h-screen antialiased bg-slate-50 text-slate-900">
        {children}
      </body>
    </html>
  );
}
