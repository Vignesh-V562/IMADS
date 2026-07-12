import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "IMADS AI Detector - Token-level AI Text Analysis",
  description: "Analyze sentences and highlight AI-generated tokens using Microsoft DeBERTa-v3 token classification.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}

