import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "HeartShield — Research workspace",
  description: "A careful, academic workspace for exploring stacked machine learning on heart disease datasets."
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return <html lang="en"><body>{children}</body></html>;
}
