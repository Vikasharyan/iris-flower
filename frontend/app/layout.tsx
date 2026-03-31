import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Iris Flower Prediction System",
  description: "Machine learning-powered iris flower species classification using scikit-learn",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
