import type { Metadata } from "next";
import Link from "next/link";
import Findings from "./Findings";

export const metadata: Metadata = { title: "What we found | Oncovision", description: "Draft findings from public US surveys, including what did not hold up." };

export default function FindingsPage() {
  return (
    <main className="fx-page dark">
      <div className="page-head wrap">
        <h1 className="display">What we found</h1>
        <p>Draft research on public US surveys. Pass marks were written before each test. Not peer reviewed, and no clinician has reviewed it.</p>
      </div>
      <Findings />
      <div className="page-end wrap">
        <p>Two other results did not hold in newer data and were withdrawn.</p>
        <div className="reveal-actions">
          <Link href="/redflag" className="btn-solid">Check my numbers</Link>
          <a href="https://github.com/palashraks-afk/OncoVision" target="_blank" rel="noreferrer" className="btn-ghost on-dark">Read the papers and code</a>
        </div>
      </div>
    </main>
  );
}
